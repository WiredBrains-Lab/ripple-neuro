from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
from datetime import datetime
import struct
import sys
from typing import BinaryIO
import warnings

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    np = None


def nullstring(raw: bytes) -> str:
    """Trim a C-style byte string to its NULL termination."""
    end = raw.find(b"\x00")
    if end == -1:
        end = len(raw)
    return raw[:end].decode("utf-8", errors="replace")


def calc_gain(phys_min: int, phys_max: int, dig_min: int, dig_max: int) -> float:
    return (float(phys_max) - float(phys_min)) / (float(dig_max) - float(dig_min))


def calc_offset(gain: float, phys_max: int, dig_max: int) -> float:
    return float(phys_max) - gain * float(dig_max)


_NX_FILTERTYPE = ("none", "Butterworth", "Chebyshev")
_NEV_DIGITALLABEL_MODES = {0: "serial", 1: "parallel"}
_NF_EXTENSIONS = tuple(f".nf{i}" for i in range(1, 10))
_NS_EXTENSIONS = tuple(f".ns{i}" for i in range(1, 10))
_NEEDS_BYTESWAP = sys.byteorder != "little"


@dataclass(frozen=True)
class NxChannelHeader:
    id: int
    label: str
    frontend_id: int
    frontend_pin: int
    digital_min: int
    digital_max: int
    analog_min: int
    analog_max: int
    units: str
    highpass_freq: float
    highpass_order: int
    highpass_type: str
    lowpass_freq: float
    lowpass_order: int
    lowpass_type: str
    gain: float
    offset: float


@dataclass(frozen=True)
class NxHeader:
    version: tuple[int, int]
    label: str
    comments: str
    timestamp: int
    sampling_frequency: float
    utc_time: datetime
    num_channels: int


@dataclass
class NxPacket:
    timestamp: int
    data: object


@dataclass
class NxFile:
    header: NxHeader
    channel_headers: list[NxChannelHeader]
    data_packets: list[NxPacket]


@dataclass
class NxFlattenedFile:
    header: NxHeader
    channel_headers: list[NxChannelHeader]
    data_packets: list[NxPacket]
    data: object
    labels: list[str]


class NEVExtendedHeader:
    pass


@dataclass(frozen=True)
class NEVDigitalLabel(NEVExtendedHeader):
    label: str
    mode: str


class NEVPacket:
    pass


@dataclass(frozen=True)
class NEVDigitalInput(NEVPacket):
    timestamp: int
    reason: dict[str, bool]
    values: dict[str, int]


@dataclass(frozen=True)
class NEVHeader:
    version: tuple[int, int]
    flags: dict[str, bool]
    clock_frequency: float
    sample_frequency: float
    utc_time: datetime
    application: str
    comment: str
    timestamp: int
    extended_headers: list[NEVExtendedHeader]


@dataclass(frozen=True)
class NEVFile:
    header: NEVHeader
    packets: list[NEVPacket]


class _BinaryReader:
    def __init__(self, stream: BinaryIO):
        self._f = stream

    def read(self, n: int) -> bytes:
        data = self._f.read(n)
        if len(data) != n:
            raise EOFError(f"Expected {n} bytes, got {len(data)}")
        return data

    def read_optional(self, n: int) -> bytes:
        data = self._f.read(n)
        if len(data) not in (0, n):
            raise EOFError(f"Expected {n} bytes or EOF, got {len(data)}")
        return data

    def skip(self, n: int) -> None:
        if n <= 0:
            return
        self._f.seek(n, 1)

    def tell(self) -> int:
        return self._f.tell()

    def u8(self) -> int:
        return struct.unpack("<B", self.read(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self.read(2))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.read(4))[0]

    def datetime(self) -> datetime:
        year = self.u16()
        month = self.u16()
        _dow = self.u16()
        day = self.u16()
        hour = self.u16()
        minute = self.u16()
        second = self.u16()
        ms = self.u16()
        return datetime(year, month, day, hour, minute, second, ms * 1000)


def _read_f32_matrix(reader: _BinaryReader, rows: int, cols: int) -> list[list[float]]:
    values = array("f")
    values.frombytes(reader.read(rows * cols * 4))
    if _NEEDS_BYTESWAP:
        values.byteswap()
    return [values[r * cols : (r + 1) * cols].tolist() for r in range(rows)]


def _read_i16_matrix(reader: _BinaryReader, rows: int, cols: int) -> list[list[int]]:
    values = array("h")
    values.frombytes(reader.read(rows * cols * 2))
    if _NEEDS_BYTESWAP:
        values.byteswap()
    return [values[r * cols : (r + 1) * cols].tolist() for r in range(rows)]


def _resolve_as_numpy(as_numpy: bool | None) -> bool:
    if as_numpy is None:
        return np is not None
    return as_numpy and (np is not None)


def _flatten_nx_file(nx_file: NxFile, *, as_numpy: bool | None = None) -> NxFlattenedFile:
    """
    Return an NxFlattenedFile with:
    - all original NxFile fields (header, channel_headers, data_packets)
    - `data`: data_packets concatenated across rows (time)
    - `labels`: channel header labels aligned with data columns
    """
    labels = [channel.label for channel in nx_file.channel_headers]
    num_channels = nx_file.header.num_channels
    use_numpy = _resolve_as_numpy(as_numpy)

    if not nx_file.data_packets:
        if use_numpy:
            data = np.empty((0, num_channels), dtype=np.float64)
        else:
            data = []
        return NxFlattenedFile(
            header=nx_file.header,
            channel_headers=nx_file.channel_headers,
            data_packets=nx_file.data_packets,
            data=data,
            labels=labels,
        )

    if use_numpy:
        arrays = []
        for i, packet in enumerate(nx_file.data_packets):
            arr = packet.data
            if np is not None and isinstance(arr, np.ndarray):
                packet_array = arr
            else:
                packet_array = np.asarray(arr)
            if packet_array.ndim != 2:
                raise ValueError(f"Packet {i} data must be 2D, got ndim={packet_array.ndim}")
            if packet_array.shape[1] != num_channels:
                raise ValueError(
                    f"Packet {i} channel count mismatch: expected {num_channels}, got {packet_array.shape[1]}"
                )
            arrays.append(packet_array)
        data = np.concatenate(arrays, axis=0)
    else:
        rows: list[list[int | float]] = []
        for i, packet in enumerate(nx_file.data_packets):
            packet_data = packet.data
            if np is not None and isinstance(packet_data, np.ndarray):
                if packet_data.ndim != 2:
                    raise ValueError(f"Packet {i} data must be 2D, got ndim={packet_data.ndim}")
                if packet_data.shape[1] != num_channels:
                    raise ValueError(
                        f"Packet {i} channel count mismatch: expected {num_channels}, got {packet_data.shape[1]}"
                    )
                rows.extend(packet_data.tolist())
                continue

            for row in packet_data:
                if len(row) != num_channels:
                    raise ValueError(f"Packet {i} channel count mismatch: expected {num_channels}, got {len(row)}")
                rows.append(list(row))
        data = rows

    return NxFlattenedFile(
        header=nx_file.header,
        channel_headers=nx_file.channel_headers,
        data_packets=nx_file.data_packets,
        data=data,
        labels=labels,
    )


def flatten(nx_file: NxFile, *, as_numpy: bool | None = None) -> NxFlattenedFile:
    return _flatten_nx_file(nx_file, as_numpy=as_numpy)


def _read_nx_channel_headers(reader: _BinaryReader, num_channels: int, magic: bytes) -> list[NxChannelHeader]:
    headers: list[NxChannelHeader] = []
    for _ in range(num_channels):
        channel_magic = reader.read(2)
        if channel_magic != magic:
            raise ValueError(f"Unexpected channel header magic {channel_magic!r}, expected {magic!r}")

        channel_id = reader.u16()
        label = nullstring(reader.read(16))
        frontend_id = reader.u8()
        frontend_pin = reader.u8()
        digital_min = reader.i16()
        digital_max = reader.i16()
        analog_min = reader.i16()
        analog_max = reader.i16()
        units = nullstring(reader.read(16))
        highpass_freq = reader.u32()
        highpass_order = reader.u32()
        highpass_type = reader.u16()
        lowpass_freq = reader.u32()
        lowpass_order = reader.u32()
        lowpass_type = reader.u16()

        gain = calc_gain(analog_min, analog_max, digital_min, digital_max)
        offset = calc_offset(gain, analog_max, digital_max)

        headers.append(
            NxChannelHeader(
                id=channel_id,
                label=label,
                frontend_id=frontend_id,
                frontend_pin=frontend_pin,
                digital_min=digital_min,
                digital_max=digital_max,
                analog_min=analog_min,
                analog_max=analog_max,
                units=units,
                highpass_freq=highpass_freq / 1000.0,
                highpass_order=highpass_order,
                highpass_type=_NX_FILTERTYPE[highpass_type],
                lowpass_freq=lowpass_freq / 1000.0,
                lowpass_order=lowpass_order,
                lowpass_type=_NX_FILTERTYPE[lowpass_type],
                gain=gain,
                offset=offset,
            )
        )
    return headers


def read_nfx(
    fname: str,
    *,
    applygain: bool = True,
    read_packets: bool = True,
    as_numpy: bool | None = None,
    flatten: bool = False,
) -> NxFile | NxFlattenedFile:
    """Read an NFx file and return an NxFile, or NxFlattenedFile if flatten=True."""
    if not fname.lower().endswith(_NF_EXTENSIONS):
        warnings.warn(f"Attempting to load {fname} as NFx, but suffix does not match!", stacklevel=2)
    use_numpy = _resolve_as_numpy(as_numpy)

    with open(fname, "rb") as f:
        reader = _BinaryReader(f)

        magic = reader.read(8)
        if magic != b"NEUCDFLT":
            raise ValueError(f"Unexpected magic {magic!r}")

        ver_major = reader.u8()
        ver_minor = reader.u8()
        header_size = reader.u32()
        label = nullstring(reader.read(16))
        comments = nullstring(reader.read(200))
        app = nullstring(reader.read(52))
        if app:
            comments = f"{comments}; Application = {app}"
        processor_timestamp = reader.u32()
        sampling_period = reader.u32()
        clock_frequency = reader.u32()
        utc_time = reader.datetime()
        num_channels = reader.u32()

        nx_header = NxHeader(
            version=(ver_major, ver_minor),
            label=label,
            comments=comments,
            timestamp=processor_timestamp,
            sampling_frequency=clock_frequency / sampling_period,
            utc_time=utc_time,
            num_channels=num_channels,
        )

        channel_headers = _read_nx_channel_headers(reader, num_channels, b"FC")
        if reader.tell() != header_size:
            raise ValueError(f"Header size mismatch: at {reader.tell()}, expected {header_size}")

        packets: list[NxPacket] = []
        if read_packets:
            gains = [ch.gain for ch in channel_headers]
            offsets = [ch.offset for ch in channel_headers]
            if use_numpy:
                np_gains = np.asarray(gains, dtype=np.float64)
                np_offsets = np.asarray(offsets, dtype=np.float64)

            while True:
                packet_header = reader.read_optional(9)
                if not packet_header:
                    break
                packet_magic, timestamp, num_points = struct.unpack("<BII", packet_header)
                if packet_magic != 1:
                    raise ValueError(f"Unexpected data packet marker {packet_magic}")

                if use_numpy:
                    raw = reader.read(num_points * num_channels * 4)
                    data = np.frombuffer(raw, dtype="<f4").reshape((num_points, num_channels)).copy()
                    if applygain:
                        data = (data.astype(np.float64) * np_gains + np_offsets).astype(np.float32)
                else:
                    data = _read_f32_matrix(reader, num_points, num_channels)
                    if applygain:
                        for row in data:
                            for c in range(num_channels):
                                row[c] = row[c] * gains[c] + offsets[c]
                            # Julia writes gain-adjusted NFx data back into Float32.
                            row[:] = array("f", row)

                packets.append(NxPacket(timestamp=timestamp, data=data))

        nx_file = NxFile(header=nx_header, channel_headers=channel_headers, data_packets=packets)
        if flatten:
            return _flatten_nx_file(nx_file, as_numpy=as_numpy)
        return nx_file


def read_nsx(
    fname: str,
    *,
    applygain: bool = True,
    read_packets: bool = True,
    as_numpy: bool | None = None,
    flatten: bool = False,
) -> NxFile | NxFlattenedFile:
    """Read an NSx file and return an NxFile, or NxFlattenedFile if flatten=True."""
    if not fname.lower().endswith(_NS_EXTENSIONS):
        warnings.warn(f"Attempting to load {fname} as NSx, but suffix does not match!", stacklevel=2)
    use_numpy = _resolve_as_numpy(as_numpy)

    with open(fname, "rb") as f:
        reader = _BinaryReader(f)

        magic = reader.read(8)
        if magic not in (b"BRSMPGRP", b"NEURALCD", b"NEURALSG"):
            raise ValueError(f"Unexpected magic {magic!r}")

        timestamp_bytes = 64 if magic == b"BRSMPGRP" else 32

        ver_major = reader.u8()
        ver_minor = reader.u8()
        header_size = reader.u32()
        label = nullstring(reader.read(16))
        comments = nullstring(reader.read(256))
        sampling_period = reader.u32()
        clock_frequency = reader.u32()
        utc_time = reader.datetime()
        num_channels = reader.u32()

        nx_header = NxHeader(
            version=(ver_major, ver_minor),
            label=label,
            comments=comments,
            timestamp=0,
            sampling_frequency=clock_frequency / sampling_period,
            utc_time=utc_time,
            num_channels=num_channels,
        )

        channel_headers = _read_nx_channel_headers(reader, num_channels, b"CC")
        if reader.tell() != header_size:
            raise ValueError(f"Header size mismatch: at {reader.tell()}, expected {header_size}")

        packets: list[NxPacket] = []
        if read_packets:
            gains = [ch.gain for ch in channel_headers]
            offsets = [ch.offset for ch in channel_headers]
            if use_numpy:
                np_gains = np.asarray(gains, dtype=np.float64)
                np_offsets = np.asarray(offsets, dtype=np.float64)

            packet_fmt = "<BQI" if timestamp_bytes == 64 else "<BII"
            packet_header_size = 13 if timestamp_bytes == 64 else 9
            while True:
                packet_header = reader.read_optional(packet_header_size)
                if not packet_header:
                    break
                unpacked = struct.unpack(packet_fmt, packet_header)
                packet_magic = unpacked[0]
                timestamp = unpacked[1]
                num_points = unpacked[2]
                if packet_magic != 1:
                    raise ValueError(f"Unexpected data packet marker {packet_magic}")

                if use_numpy:
                    raw = reader.read(num_points * num_channels * 2)
                    data_i16 = np.frombuffer(raw, dtype="<i2").reshape((num_points, num_channels)).copy()
                    if applygain:
                        data = data_i16.astype(np.float64) * np_gains + np_offsets
                    else:
                        data = data_i16
                else:
                    data_i16 = _read_i16_matrix(reader, num_points, num_channels)
                    if applygain:
                        data: list[list[float]] = []
                        for row in data_i16:
                            data.append([row[c] * gains[c] + offsets[c] for c in range(num_channels)])
                    else:
                        data = data_i16

                packets.append(NxPacket(timestamp=timestamp, data=data))

        nx_file = NxFile(header=nx_header, channel_headers=channel_headers, data_packets=packets)
        if flatten:
            return _flatten_nx_file(nx_file, as_numpy=as_numpy)
        return nx_file


def read_nev(fname: str, *, read_packets: bool = True) -> NEVFile:
    """Read a NEV file and return a NEVFile."""
    if not fname.lower().endswith(".nev"):
        warnings.warn(f"Attempting to load {fname} as NEV, but suffix does not match!", stacklevel=2)

    with open(fname, "rb") as f:
        reader = _BinaryReader(f)

        magic = reader.read(8)
        if magic != b"NEURALEV":
            raise ValueError(f"Unexpected magic {magic!r}")

        ver_major = reader.u8()
        ver_minor = reader.u8()
        flagsbits = reader.u16()
        flags = {"spikewaveforms16bit": (flagsbits & 0x01) != 0}
        header_size = reader.u32()
        packet_size = reader.u32()
        clock_frequency = float(reader.u32())
        sample_frequency = float(reader.u32())
        utc_time = reader.datetime()
        application = nullstring(reader.read(32))
        comment = nullstring(reader.read(200))
        reader.skip(52)
        timestamp = reader.u32()
        num_headers = reader.u32()

        extended_headers: list[NEVExtendedHeader] = []
        for _ in range(num_headers):
            hmagic = reader.read(8)
            if hmagic == b"DIGLABEL":
                label = nullstring(reader.read(16))
                mode = reader.u8()
                extended_headers.append(NEVDigitalLabel(label=label, mode=_NEV_DIGITALLABEL_MODES[mode]))
                reader.skip(7)
                continue

            warnings.warn(f'Have not implemented Extended Header named "{hmagic.decode(errors="replace")}" yet!', stacklevel=2)
            reader.skip(24)

        header = NEVHeader(
            version=(ver_major, ver_minor),
            flags=flags,
            clock_frequency=clock_frequency,
            sample_frequency=sample_frequency,
            utc_time=utc_time,
            application=application,
            comment=comment,
            timestamp=timestamp,
            extended_headers=extended_headers,
        )

        if reader.tell() != header_size:
            raise ValueError(f"Header size mismatch: at {reader.tell()}, expected {header_size}")

        packets: list[NEVPacket] = []
        if read_packets:
            while True:
                start = reader.read_optional(4)
                if not start:
                    break
                timestamp = struct.unpack("<I", start)[0]
                packet_id = reader.u16()

                if packet_id == 0:
                    bitreason = reader.u8()
                    reason = {
                        "parallel": (bitreason & 0x01) != 0,
                        "sma1": (bitreason & 0x02) != 0,
                        "sma2": (bitreason & 0x04) != 0,
                        "sma3": (bitreason & 0x08) != 0,
                        "sma4": (bitreason & 0x10) != 0,
                        "periodic": (bitreason & 0x40) != 0,
                        "serial": (bitreason & 0x80) != 0,
                    }
                    reader.skip(1)
                    values = {
                        "parallel": reader.u16(),
                        "sma1": reader.i16(),
                        "sma2": reader.i16(),
                        "sma3": reader.i16(),
                        "sma4": reader.i16(),
                    }
                    packets.append(NEVDigitalInput(timestamp=timestamp, reason=reason, values=values))
                    reader.skip(packet_size - 18)
                    continue

                warnings.warn(f"Have not implemented Packet with ID {packet_id} yet!", stacklevel=2)
                reader.skip(packet_size - 6)

        return NEVFile(header=header, packets=packets)


def _detect_file_type(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".nev"):
        return "nev"
    if lower.endswith(_NS_EXTENSIONS):
        return "nsx"
    if lower.endswith(_NF_EXTENSIONS):
        return "nfx"
    raise ValueError(f"Could not infer Ripple file type from extension for {path}")


def _print_nx_metadata(nx: NxFile, path: str, file_type: str, include_packets: bool) -> None:
    print(f"File: {path}")
    print(f"Type: {file_type.upper()}")
    print(f"Version: {nx.header.version[0]}.{nx.header.version[1]}")
    print(f"Label: {nx.header.label}")
    print(f"Comments: {nx.header.comments}")
    print(f"Timestamp: {nx.header.timestamp}")
    print(f"UTC Time: {nx.header.utc_time.isoformat(timespec='milliseconds')}")
    print(f"Sampling Frequency (Hz): {nx.header.sampling_frequency}")
    print(f"Channels: {nx.header.num_channels}")
    print(f"Parsed Channel Headers: {len(nx.channel_headers)}")
    if nx.channel_headers:
        ch0 = nx.channel_headers[0]
        print(
            "First Channel: "
            f"id={ch0.id}, label={ch0.label}, units={ch0.units}, "
            f"highpass={ch0.highpass_freq}Hz/{ch0.highpass_type}, "
            f"lowpass={ch0.lowpass_freq}Hz/{ch0.lowpass_type}"
        )

    if include_packets:
        print(f"Data Packets Parsed: {len(nx.data_packets)}")
        if nx.data_packets:
            p0 = nx.data_packets[0]
            num_rows = len(p0.data)
            num_cols = len(p0.data[0]) if p0.data else 0
            print(f"First Packet: timestamp={p0.timestamp}, shape={num_rows}x{num_cols}")
    else:
        print("Data Packets Parsed: skipped (use --read-packets)")


def _print_nev_metadata(nev: NEVFile, path: str, include_packets: bool) -> None:
    print(f"File: {path}")
    print("Type: NEV")
    print(f"Version: {nev.header.version[0]}.{nev.header.version[1]}")
    print(f"Application: {nev.header.application}")
    print(f"Comment: {nev.header.comment}")
    print(f"Timestamp: {nev.header.timestamp}")
    print(f"UTC Time: {nev.header.utc_time.isoformat(timespec='milliseconds')}")
    print(f"Clock Frequency (Hz): {nev.header.clock_frequency}")
    print(f"Sample Frequency (Hz): {nev.header.sample_frequency}")
    print(f"Extended Headers: {len(nev.header.extended_headers)}")
    if include_packets:
        print(f"Packets Parsed: {len(nev.packets)}")
    else:
        print("Packets Parsed: skipped (use --read-packets)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read Ripple NSx/NFx/NEV files and print metadata.")
    parser.add_argument("path", help="Path to a Ripple file (.nsx, .nfx, .nev)")
    parser.add_argument(
        "--read-packets",
        action="store_true",
        help="Parse packet data and include packet summary (slower for large files).",
    )
    parser.add_argument(
        "--no-gain",
        action="store_true",
        help="For NSx/NFx files, keep packet data in digital units when --read-packets is used.",
    )
    parser.add_argument(
        "--numpy",
        dest="numpy",
        action="store_true",
        default=None,
        help="Prefer NumPy arrays for packet data when available (default: auto).",
    )
    parser.add_argument(
        "--no-numpy",
        dest="numpy",
        action="store_false",
        help="Force pure-Python packet arrays even if NumPy is installed.",
    )
    args = parser.parse_args(argv)

    file_type = _detect_file_type(args.path)

    if file_type == "nfx":
        nx = read_nfx(
            args.path,
            applygain=not args.no_gain,
            read_packets=args.read_packets,
            as_numpy=args.numpy,
        )
        _print_nx_metadata(nx, args.path, file_type, args.read_packets)
        return 0

    if file_type == "nsx":
        nx = read_nsx(
            args.path,
            applygain=not args.no_gain,
            read_packets=args.read_packets,
            as_numpy=args.numpy,
        )
        _print_nx_metadata(nx, args.path, file_type, args.read_packets)
        return 0

    nev = read_nev(args.path, read_packets=args.read_packets)
    _print_nev_metadata(nev, args.path, args.read_packets)
    return 0


__all__ = [
    "NxChannelHeader",
    "NxHeader",
    "NxPacket",
    "NxFile",
    "NxFlattenedFile",
    "NEVFile",
    "NEVHeader",
    "NEVExtendedHeader",
    "NEVDigitalInput",
    "NEVDigitalLabel",
    "NEVPacket",
    "flatten",
    "read_nfx",
    "read_nsx",
    "read_nev",
    "main",
]
