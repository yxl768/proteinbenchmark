"""Record observed tensor placement without requiring Accelerate metadata."""
from collections.abc import Mapping


def device_metadata(model):
    mapping = getattr(model, 'hf_device_map', None)
    return {
        'device_map': {str(k): str(v) for k, v in mapping.items()} if isinstance(mapping, Mapping) else None,
        'device_map_source': 'hf_device_map' if isinstance(mapping, Mapping) else 'unavailable',
        'parameter_devices': sorted({str(p.device) for p in model.parameters()}),
        'buffer_devices': sorted({str(b.device) for b in model.buffers()}),
    }
