"""The EMIT methane chain v1 on one gridded scene: plumes kept, a look per area, hashes.

`EmitPlumes` wires operators that already exist, in order (#503): radtrax's unit
absorption target and matched filter on ln L, plumax's threshold mask and
components, plume vetting, the column-to-mass conversion, the effective wind
speed, the IME flux and the footprints, and hashes the computation as
h_chain = SHA-256(h_pre ‖ h_model ‖ h_post ‖ h(κ)).
"""

from __future__ import annotations

from plumax.pipelines._src.emit_plumes import (
    ChainHashes,
    EmitPlumes,
    EmitPlumesResult,
)


__all__ = [
    "ChainHashes",
    "EmitPlumes",
    "EmitPlumesResult",
]
