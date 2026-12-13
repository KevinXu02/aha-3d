"""Bounded, best-effort detection of transport fallback in app-server stderr."""
import codecs
import os
from pathlib import Path
import stat


MAX_SCAN_BYTES = 4 * 1024 * 1024
CHUNK_SIZE = 65536
OVERLAP_BYTES = 64
FALLBACK_PHRASE = 'falling back from websockets to https'
TAIL_KEEP = len(FALLBACK_PHRASE) - 1


class TransportMonitor:
    """Track fallback lines for one stderr writer without publishing their contents."""

    def __init__(self, stderr_path, *, bound_dev_ino=None, initial_offset=None):
        self.path = Path(stderr_path)
        self._bound_dev_ino = bound_dev_ino
        self._continuity_lost = False
        self._overlap_bytes = b''
        if bound_dev_ino is not None and initial_offset is not None:
            self._offset = max(0, int(initial_offset))
        else:
            try:
                st = os.lstat(self.path)
                if stat.S_ISREG(st.st_mode):
                    self._bound_dev_ino = (st.st_dev, st.st_ino)
                    self._offset = st.st_size
                else:
                    self._continuity_lost = True
                    self._offset = 0
            except Exception:
                self._bound_dev_ino = None
                self._offset = 0
        self._reset_text_state()
        self._fallback_previously_observed = False
        self._begin_complete = False

    def _reset_text_state(self):
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._ansi_state = 'normal'
        self._tail = ''
        self._line_matched = False

    def _strip_ansi_stream(self, text: str) -> str:
        state = self._ansi_state
        clean = []
        for ch in text:
            if state == 'normal':
                if ch == '\x1b':
                    state = 'esc'
                else:
                    clean.append(ch)
            elif ch in '\r\n':
                # An unterminated escape must not hide the next line.
                state = 'normal'
                clean.append('\n')
            elif state == 'esc':
                if ch == '[':
                    state = 'csi'
                elif ch == ']':
                    state = 'osc'
                elif ch != '\x1b':
                    state = 'normal'
            elif state == 'csi':
                if '@' <= ch <= '~':
                    state = 'normal'
            elif state == 'osc':
                if ch == '\x07':
                    state = 'normal'
                elif ch == '\x1b':
                    state = 'osc_esc'
            elif state == 'osc_esc':
                if ch == '\\':
                    state = 'normal'
                elif ch != '\x1b':
                    state = 'osc'
        self._ansi_state = state
        return ''.join(clean)

    def _feed_text(self, text: str) -> int:
        clean = self._strip_ansi_stream(text).replace('\r\n', '\n').replace('\r', '\n')
        segments = clean.split('\n')
        last = segments.pop()
        count = 0
        for seg in segments:
            buf = self._tail + seg.lower()
            if not self._line_matched and FALLBACK_PHRASE in buf:
                count += 1
            self._tail = ''
            self._line_matched = False

        buf = self._tail + last.lower()
        if not self._line_matched and FALLBACK_PHRASE in buf:
            count += 1
            self._line_matched = True
        self._tail = buf[-TAIL_KEEP:] if TAIL_KEEP else ''
        return count

    def _read_overlap(self, f, size=OVERLAP_BYTES) -> bytes:
        size = min(size, self._offset)
        try:
            f.seek(self._offset - size)
            data = f.read(size)
            return data if len(data) == size else b''
        except OSError:
            return b''

    def _reset_at(self, f, offset):
        self._offset = offset
        self._reset_text_state()
        self._overlap_bytes = self._read_overlap(f)

    def _scan(self) -> tuple[int, bool]:
        if self._continuity_lost:
            return 0, False
        flags = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
        try:
            fd = os.open(self.path, flags)
        except OSError:
            # Symlinks and sockets can fail to open before the descriptor check.
            self._continuity_lost = not stat.S_ISREG(os.lstat(self.path).st_mode)
            self._reset_text_state()
            return 0, False

        f = None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                self._continuity_lost = True
                self._reset_text_state()
                return 0, False
            f = os.fdopen(fd, 'rb')
        finally:
            if f is None:
                os.close(fd)

        with f:
            dev_ino = (st.st_dev, st.st_ino)
            scan_end = st.st_size
            if self._bound_dev_ino is None:
                self._bound_dev_ino = dev_ino
            elif dev_ino != self._bound_dev_ino:
                self._continuity_lost = True
                self._reset_text_state()
                return 0, False

            remaining = scan_end - self._offset
            if remaining < 0 or remaining > MAX_SCAN_BYTES:
                self._reset_at(f, scan_end)
                return 0, False

            # A truncate and rewrite can preserve both inode and apparent growth.
            if self._offset > 0:
                if not self._overlap_bytes:
                    self._overlap_bytes = self._read_overlap(f)
                elif self._read_overlap(f, len(self._overlap_bytes)) != self._overlap_bytes:
                    self._reset_at(f, scan_end)
                    return 0, False

            f.seek(self._offset)
            count = 0
            complete = True
            while remaining > 0:
                chunk = f.read(min(CHUNK_SIZE, remaining))
                if chunk == b'':
                    self._reset_at(f, f.tell())
                    complete = False
                    break
                self._offset += len(chunk)
                self._overlap_bytes = (self._overlap_bytes + chunk)[-OVERLAP_BYTES:]
                remaining -= len(chunk)
                decoded = self._decoder.decode(chunk, final=False)
                count += self._feed_text(decoded)
            return count, complete

    def begin_attempt(self) -> None:
        try:
            count, complete = self._scan()
            self._fallback_previously_observed = bool(self._fallback_previously_observed or count > 0)
            self._begin_complete = bool(complete)
        except Exception:
            self._reset_text_state()
            self._begin_complete = False

    def finish_attempt(self) -> dict:
        begin_ok = bool(self._begin_complete)
        try:
            try:
                count, finish_complete = self._scan()
            except Exception:
                self._reset_text_state()
                count, finish_complete = 0, False
            stderr_scan_complete = bool(begin_ok and finish_complete)
            observed_in_interval = bool(count > 0 and stderr_scan_complete)
            prev_observed = bool(self._fallback_previously_observed)
            self._fallback_previously_observed = bool(self._fallback_previously_observed or count > 0)
            return dict(
                provider_transport='https_fallback_observed' if observed_in_interval else 'unknown',
                fallback_signature_count=int(count) if stderr_scan_complete else 0,
                fallback_observed_in_interval=observed_in_interval,
                fallback_previously_observed=prev_observed,
                stderr_scan_complete=stderr_scan_complete,
                attribution='attempt_interval',
            )
        finally:
            self._begin_complete = False
