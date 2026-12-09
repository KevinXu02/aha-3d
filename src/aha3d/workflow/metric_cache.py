"""Reuse metric results for the same evidence and evaluation configuration."""
from pathlib import Path
from aha3d.io import signature, write_frozen, read


def packet_paths(work, packet, runtime):
    identity = dict(packet=packet,runtime=runtime)
    folder = Path(work)/'metrics/by_input'/signature(identity)
    write_frozen(folder/'packet.json',packet)
    write_frozen(folder/'runtime.json',runtime)
    return dict(packet=packet,path=str(folder/'packet.json'),runtime=str(folder/'runtime.json'),out=str(folder/'scores.json'))


def attempt_log(folder):
    """Keep prior metric logs; an unclosed producer needs explicit inspection."""
    folder=Path(folder)
    for receipt in folder.glob('*.log.process.json'):
        if 'returncode' not in read(receipt):
            raise ValueError('Previous metric producer has no recorded exit: '+str(receipt))
    number=1
    while True:
        log=folder/('attempt_%02d.log'%number)
        if not any(Path(str(log)+suffix).exists() for suffix in ('','.process.json','.exit')):
            return log
        number+=1
