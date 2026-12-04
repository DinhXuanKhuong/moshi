"""Render assistant history locally with eSpeak NG word onset events."""

import ctypes as ct
from ctypes.util import find_library


class Event(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int), ("message_id", ct.c_uint), ("position", ct.c_int),
        ("length", ct.c_int), ("milliseconds", ct.c_int), ("sample", ct.c_int),
        ("user_data", ct.c_void_p), ("value", ct.c_uint64),
    ]


Callback = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_short), ct.c_int, ct.POINTER(Event))


class Espeak:
    def __init__(self):
        library = find_library("espeak-ng")
        if not library:
            raise RuntimeError("Install libespeak-ng1 and espeak-ng-data before generating replay audio")
        self.lib = ct.CDLL(library)
        self.rate = self.lib.espeak_Initialize(2, 0, None, 0x8000)
        if self.rate <= 0 or self.lib.espeak_SetVoiceByName(b"en-us"):
            raise RuntimeError("Could not initialize the eSpeak NG en-us voice")
        if self.lib.espeak_SetParameter(1, 155, 0):
            raise RuntimeError("Could not set eSpeak NG speaking rate")
        self.lib.espeak_Info.restype = ct.c_char_p
        self.version = self.lib.espeak_Info(None).decode()
        self.callback = Callback(self.receive)
        self.lib.espeak_SetSynthCallback.argtypes = [Callback]
        self.lib.espeak_SetSynthCallback(self.callback)
        self.lib.espeak_Synth.argtypes = [
            ct.c_char_p, ct.c_size_t, ct.c_uint, ct.c_int, ct.c_uint,
            ct.c_uint, ct.c_void_p, ct.c_void_p,
        ]

    def receive(self, pcm, count, events):
        if pcm and count:
            self.chunks.append(ct.string_at(pcm, count * 2))
        index = 0
        while events and events[index].kind:
            event = events[index]
            if event.kind == 1 and event.position > 0:
                self.onsets.setdefault(event.position - 1, event.milliseconds)
            index += 1
        return 0

    def render(self, transcript):
        self.chunks = []
        self.onsets = {}
        encoded = transcript.encode("utf-8")
        if self.lib.espeak_Synth(encoded, len(encoded) + 1, 0, 1, 0, 2, None, None):
            raise RuntimeError("eSpeak NG synthesis failed")
        if not self.chunks or not self.onsets:
            raise ValueError("Assistant transcript produced no aligned speech")
        return b"".join(self.chunks), sorted(self.onsets.items())
