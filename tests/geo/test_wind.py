"""EffectiveWindSpeed: the calibration from the 10 m wind to U_eff (#488)."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pipekit_ops import dumps, loads, pipeline_hash

from plumax import geo
from plumax._src.errors import ParameterError
from plumax.geo import EffectiveWindSpeed


def _log() -> EffectiveWindSpeed:
    return EffectiveWindSpeed(form="log", slope=1.0, intercept=0.6, source="test")


def _linear() -> EffectiveWindSpeed:
    return EffectiveWindSpeed(form="linear", slope=0.8, intercept=0.3, source="test")


@pytest.mark.parametrize("u10", [1.0, 3.0, 8.0])
def test_forms_match_hand_calculations(u10: float) -> None:
    # the wind (u10, 0) and (0, -u10) have the same speed
    for u, v in [(u10, 0.0), (0.0, -u10)]:
        out_log = _log()(u, v)
        out_lin = _linear()(u, v)
        assert float(out_log["u10_m_s"]) == pytest.approx(u10)
        assert float(out_log["u_eff_m_s"]) == pytest.approx(np.log(u10) + 0.6)
        assert float(out_lin["u_eff_m_s"]) == pytest.approx(0.8 * u10 + 0.3)


def test_components_combine_as_a_speed() -> None:
    assert float(_linear()(3.0, 4.0)["u10_m_s"]) == pytest.approx(5.0)


def test_calm_wind_is_clipped_and_flagged() -> None:
    for op in (_log(), _linear()):
        out = op(0.0, 0.0)
        assert bool(out["clipped"])
        assert np.isfinite(float(out["u_eff_m_s"]))
        assert float(out["u_eff_m_s"]) >= 0.0
    # log form at the floor: ln(0.5) + 0.6 < 0, so U_eff is clipped at 0
    assert float(_log()(0.0, 0.0)["u_eff_m_s"]) == 0.0


def test_negative_ueff_above_floor_is_clipped_and_flagged() -> None:
    op = EffectiveWindSpeed(form="log", slope=1.0, intercept=-2.0, source="test")
    out = op(1.0, 0.0)  # ln 1 - 2 < 0 although U10 is above the floor
    assert float(out["u_eff_m_s"]) == 0.0
    assert bool(out["clipped"])


def test_ordinary_wind_is_not_flagged() -> None:
    assert not bool(_log()(3.0, 0.0)["clipped"])


def test_calibration_is_in_the_pipeline_hash_and_round_trips() -> None:
    a = _linear()
    b = EffectiveWindSpeed(form="linear", slope=0.9, intercept=0.3, source="test")
    assert pipeline_hash(a) != pipeline_hash(b)
    rebuilt = loads(dumps(a))
    assert pipeline_hash(rebuilt) == pipeline_hash(a)
    assert json.loads(json.dumps(rebuilt.get_config())) == a.get_config()
    assert float(rebuilt(3.0, 4.0)["u_eff_m_s"]) == float(a(3.0, 4.0)["u_eff_m_s"])


def test_jit_and_vmap_agree_with_a_loop() -> None:
    op = _log()
    u = jnp.array([0.0, 1.0, 3.0, -4.0, 8.0])
    v = jnp.array([0.0, 0.0, 4.0, 3.0, 6.0])
    loop = np.array([float(op(a, b)["u_eff_m_s"]) for a, b in zip(u, v, strict=True)])
    batched = op(u, v)
    jitted = jax.jit(lambda a, b: op(a, b))(u, v)
    vmapped = jax.vmap(lambda a, b: op(a, b))(u, v)
    for out in (batched, jitted, vmapped):
        np.testing.assert_allclose(np.asarray(out["u_eff_m_s"]), loop, rtol=1e-6)


def test_varon2018_preset_uses_the_printed_coefficients() -> None:
    op = EffectiveWindSpeed.varon2018_ghgsat(slope=1.0)
    assert (op.form, op.slope, op.intercept) == ("log", 1.0, 0.6)
    assert "10.5194/amt-11-5673-2018" in op.source and "Eq. (12)" in op.source
    assert float(op(3.0, 0.0)["u_eff_m_s"]) == pytest.approx(np.log(3.0) + 0.6)
    for bad in (0.8, 1.2):
        with pytest.raises(ParameterError):
            EffectiveWindSpeed.varon2018_ghgsat(slope=bad)


def test_invalid_configuration_raises() -> None:
    with pytest.raises(ParameterError):
        EffectiveWindSpeed(
            form="log", slope=1, intercept=0, source="x", min_wind_m_s=0.0
        )


def test_exported_from_geo() -> None:
    from plumax.geo import wind

    assert geo.EffectiveWindSpeed is wind.EffectiveWindSpeed
