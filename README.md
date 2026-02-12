# ripple-neuro

Python tools for reading Ripple Neuro NSx, NFx, and NEV files.

This package is a direct Python port of the original Julia implementation, with additional ergonomics for data access (`flatten`) and optional NumPy acceleration.

## Installation

```bash
pip install ripple-neuro
```

Optional NumPy acceleration:

```bash
pip install "ripple-neuro[numpy]"
```

## Quick Start

```python
from ripple import read_nsx, flatten

# Default behavior:
# - read_packets=True
# - as_numpy auto-detects (NumPy if available, otherwise Python lists)
nx = read_nsx("recording.ns5")

print(nx.header.sampling_frequency)
print(nx.channel_headers[0].label)
print(len(nx.data_packets))
```

Flatten packet data for direct access:

```python
from ripple import read_nfx

flat = read_nfx("recording.nf3", flatten=True)

print(flat.labels)       # channel labels aligned to columns
print(flat.data.shape)   # NumPy array when NumPy is available
```

Equivalent explicit call:

```python
from ripple import read_nfx, flatten

nx = read_nfx("recording.nf3")
flat = flatten(nx)
```

## API Overview

- `read_nfx(path, applygain=True, read_packets=True, as_numpy=None, flatten=False)`
- `read_nsx(path, applygain=True, read_packets=True, as_numpy=None, flatten=False)`
- `read_nev(path, read_packets=True)`
- `flatten(nx_file, as_numpy=None)`

`as_numpy` behavior:

- `None` (default): use NumPy when installed, else fallback to Python lists
- `True`: prefer NumPy, still fallback to Python lists if unavailable
- `False`: force Python list-backed packet data

## CLI

The package installs a `ripple` command:

```bash
ripple /path/to/file.nf3
ripple /path/to/file.ns5 --read-packets
ripple /path/to/file.ns5 --no-numpy
```

Or run as a module:

```bash
python -m ripple /path/to/file.nf3
```

## Development

Run tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Notes

- NEV support is currently limited (digital event parsing implemented; other packet/header types are partial).
- This package follows Ripple format behavior as implemented in the source port and may differ from non-Ripple Blackrock variants.
