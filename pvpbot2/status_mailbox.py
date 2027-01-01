"""Two status snapshots per run, one open writer, read over authenticated file RPC.

The slots are for latched control state only. Combat samples, inputs, events and
the final status.json / result.json receipts keep their own independent writers.
No read timeout, command or input ownership decisions live here.
"""
import hashlib
import struct
import zlib

FILENAME = 'status.live'
VERSION = 'paired_status_slots_v1'
MAX_BYTES = 512 * 1024
MIN_SLOT = 16 * 1024
MAX_SLOT = 1024 * 1024
_PREFIX = struct.Struct('<4sQII')
_DIGEST = 32
_HEAD = _PREFIX.size + _DIGEST
_MAGIC = b'PSM1'


def encode(serial, raw):
    if not (1 <= serial < 2**64 and 0 < len(raw) <= MAX_BYTES):
        raise ValueError('invalid status size or serial')
    data = zlib.compress(raw, 1)
    head = _PREFIX.pack(_MAGIC, serial, len(data), len(raw))
    return head + hashlib.sha256(head + data).digest() + data


def latest(blob, *, minimum=0):
    """Verify each independently. Never accept a mix or regress the reader."""
    width, remainder = divmod(len(blob), 2)
    if remainder or not MIN_SLOT <= width <= MAX_SLOT or width & (width-1):
        raise ValueError('incomplete status slots')
    best = None
    for offset in (0, width):
        tag, serial, size, length = _PREFIX.unpack_from(blob, offset)
        if (tag != _MAGIC or not serial or serial < minimum or
                offset != ((serial-1) % 2)*width or
                not 0 < size <= width-_HEAD or not 0 < length <= MAX_BYTES):
            continue
        start = offset + _HEAD
        data = blob[start:start+size]
        header = blob[offset:offset+_PREFIX.size]
        if hashlib.sha256(header+data).digest() != blob[start-_DIGEST:start]:
            continue
        if best is None or serial > best[0]:
            best = serial, length, data
    if best is None:
        raise ValueError('no complete current status snapshot')
    serial, length, data = best
    stream = zlib.decompressobj()
    raw = stream.decompress(data, length+1)
    if (len(raw) != length or not stream.eof or stream.unused_data or
            stream.unconsumed_tail):
        raise ValueError('inconsistent status payload')
    return serial, raw


class Slots:
    """One run, one writer. Each new version replaces the older of two slots.

    File operations are unbuffered in Python, with normal OS caching. A full
    slot can be verified even if an RPC took a concurrent partial snapshot.
    The spare copy is a transport fallback only, never a fresh heartbeat.
    """
    def __init__(self):
        self.stream = None
        self.width = MIN_SLOT
        self.serial = 0
        self.previous = None

    def start(self, path):
        if self.stream is not None:
            raise RuntimeError('status mailbox cannot reopen')
        self.stream = path.open('xb', buffering=0)
        try:
            self.stream.truncate(2*self.width)
        except BaseException:
            self.stream.close()
            raise

    def _write(self, index, frame, width):
        # A single write covers the complete header, digest and payload.
        self.stream.seek(((index-1) % 2)*width)
        if self.stream.write(frame) != len(frame):
            raise OSError('short status mailbox write')

    def put(self, frame):
        width = self.width
        while len(frame) > width:
            width *= 2
        if width > MAX_SLOT:
            raise ValueError('status mailbox overflow')
        if width != self.width:
            self.stream.truncate(2*width)
            # Move the last good version before touching the other slot.
            if self.serial % 2 == 0 and self.previous is not None:
                self._write(self.serial, self.previous, width)
            self.width = width
        self._write(self.serial+1, frame, width)
        self.serial += 1
        self.previous = frame

    def close(self):
        if self.stream is not None:
            self.stream.close()
