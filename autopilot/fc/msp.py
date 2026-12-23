"""MSP, the serial protocol of Betaflight: version 1 messages."""

from functools import reduce
from operator import xor


def pack(command, payload=b""):
    """One request to the board."""
    body = bytes([len(payload), command]) + payload
    return b"$M<" + body + bytes([reduce(xor, body)])


class Parser:
    """Finds the board's replies in a byte stream."""

    def __init__(self):
        self._data = b""

    def feed(self, data):
        """(command, payload) of each whole, undamaged reply seen so far."""
        self._data += data
        found = []
        while True:
            start = self._data.find(b"$M>")
            if start < 0:
                self._data = self._data[-2:]
                return found
            self._data = self._data[start:]
            if len(self._data) < 6 or len(self._data) < 6 + self._data[3]:
                return found
            end = 5 + self._data[3]
            if reduce(xor, self._data[3 : end + 1]):
                self._data = self._data[1:]
            else:
                found.append((self._data[4], self._data[5:end]))
                self._data = self._data[end + 1 :]
