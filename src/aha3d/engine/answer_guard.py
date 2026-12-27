"""Bound visible decision output, preserving whitespace inside JSON strings."""
DEFAULT_MAX_CHARS = None
DEFAULT_OUTSIDE_WHITESPACE = 2048
DEFAULT_TRAILING_WHITESPACE = 512


def limit(value, name):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(name + ' must be a positive integer or null (disabled)')
    return value


class JsonWhitespace:
    """Streaming lexical state only; never claims the response is valid JSON."""
    def __init__(self, outside, trailing):
        self.outside, self.trailing = outside, trailing
        self.in_string = self.escaped = self.started = self.closed = False
        self.stack, self.run = [], 0
        self.string_root = False

    def feed(self, text):
        for char in text:
            if self.in_string:
                if self.escaped: self.escaped = False
                elif char == '\\': self.escaped = True
                elif char == '"':
                    self.in_string = False
                    if self.string_root and not self.stack: self.closed = True
                continue
            if char in ' \t\r\n':
                self.run += 1
                bound = self.trailing if self.closed else self.outside
                if bound is not None and self.run > bound:
                    return ('JSON trailing' if self.closed else 'JSON string-external') + ' whitespace limit exceeded (%s characters)' % bound
                continue
            self.run = 0
            if char == '"':
                self.in_string = True
                self.string_root = not self.started
            if not self.started: self.started = True
            if char in '{[': self.stack.append(char)
            elif char in '}]' and self.stack:
                self.stack.pop()
                if not self.stack: self.closed = True
        return None


class AnswerGuard:
    """Tracks distinct message items and total visible characters for one turn."""
    def __init__(self, maximum=DEFAULT_MAX_CHARS, outside=DEFAULT_OUTSIDE_WHITESPACE,
                 trailing=DEFAULT_TRAILING_WHITESPACE):
        self.maximum = limit(maximum, 'max_answer_chars')
        self.outside = limit(outside, 'max_json_whitespace_chars')
        self.trailing = limit(trailing, 'max_json_trailing_whitespace_chars')
        self.items, self.total, self.violation = {}, 0, None

    def feed(self, text, identity=None):
        """Consume a streamed text chunk from one agent message."""
        if self.violation:
            return self.violation
        state = self.items.setdefault(identity, dict(chars=0, lexer=JsonWhitespace(self.outside, self.trailing)))
        state['chars'] += len(text)
        self.total += len(text)
        self.violation = state['lexer'].feed(text)
        if self.maximum is not None and self.total > self.maximum:
            self.violation = 'Visible answer length limit exceeded (%s characters)' % self.maximum
        return self.violation

    def observe(self, message):
        if self.violation: return self.violation
        params = message.get('params') or {}; method = message.get('method')
        if method == 'item/agentMessage/delta':
            identity = params.get('itemId', 'unidentified-agent-message')
            text = params.get('delta', '')
            if not isinstance(text, str): return None
            return self.feed(text, identity)
        elif method == 'item/completed' and params.get('item', {}).get('type') == 'agentMessage':
            item = params['item']; text = item.get('text', '')
            if not isinstance(text, str): return None
            identity = item.get('id', params.get('itemId', 'unidentified-agent-message'))
            state = self.items.setdefault(identity, dict(chars=0, lexer=JsonWhitespace(self.outside,self.trailing)))
            self.total += max(0,len(text)-state['chars']);state['chars']=max(state['chars'],len(text))
            # Covers transports that omit deltas; final text is not trusted as valid JSON.
            self.violation = JsonWhitespace(self.outside,self.trailing).feed(text)
        if self.maximum is not None and self.total > self.maximum:
            self.violation = 'Visible answer length limit exceeded (%s characters)' % self.maximum
        return self.violation
