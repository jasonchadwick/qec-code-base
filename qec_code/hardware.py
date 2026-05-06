from dataclasses import dataclass, field
import numpy as np


@dataclass
class HardwareParams:
    cx_err: float
    measure_err: float
    h_err: float

    # durations in seconds
    cx_duration: float
    init_measure_duration: float
    h_duration: float

    T1: float  # T1 time (amplitude damping) in seconds
    T2: float  # T2 time (Hahn echo / dephasing) in seconds

    def idle_error(self, duration: float) -> tuple[float, float]:
        """Returns (x_err, z_err) for a qubit idling for `duration` seconds.

        T1 contributes amplitude damping modeled as X_ERROR.
        T2 contributes dephasing modeled as Z_ERROR.
        """
        x_err = (1 - np.exp(-duration / self.T1)) / 2 if np.isfinite(self.T1) else 0.0
        z_err = (1 - np.exp(-duration / self.T2)) / 2 if np.isfinite(self.T2) else 0.0
        return x_err, z_err


def hardware_params(
        p: float,
        T1: float | None = None,
        T2: float | None = None,
        idle_err_per_us: float | None = None,
        cx_duration: float = 200e-9,
        h_duration: float = 30e-9,
        init_measure_duration: float = 500e-9,
        measure_err: float | None = None,
    ) -> HardwareParams:
    """Convenience constructor for HardwareParams.

    Args:
        p: Two-qubit gate (CX) error rate.
        T1: Amplitude-damping time in seconds. Defaults to inf (no T1 decay).
        T2: Dephasing time in seconds. Specify either T2 or idle_err_per_us.
        idle_err_per_us: Dephasing error probability per microsecond; used to
            derive T2 when T2 is not given directly.
        cx_duration: CX gate duration in seconds.
        h_duration: Hadamard gate duration in seconds.
        init_measure_duration: Qubit initialisation / measurement duration in seconds.
        measure_err: Measurement error rate. Defaults to p.
    """
    if T2 is not None and idle_err_per_us is not None:
        raise ValueError("Specify either T2 or idle_err_per_us, not both.")
    if T2 is None:
        if idle_err_per_us is None:
            idle_err_per_us = p / 10
        T2 = -1e-6 / np.log(1 - idle_err_per_us)
    if T1 is None:
        T1 = np.inf
    if measure_err is None:
        measure_err = p

    return HardwareParams(
        cx_err=p,
        measure_err=measure_err,
        h_err=p / 10,
        cx_duration=cx_duration,
        init_measure_duration=init_measure_duration,
        h_duration=h_duration,
        T1=T1,
        T2=T2,
    )


# ---------------------------------------------------------------------------
# Lightweight instruction types used by get_stim extra_instructions dicts
# ---------------------------------------------------------------------------

@dataclass
class BlockShuttleSpec:
    """Represents a block of qubits being shuttled between operations.

    Used inside ``CycleLayer.instructions`` when passed as ``extra_instructions``
    to the ``get_stim`` methods (e.g. in ``TransversalCNOTExperiment``).
    ``idle_err`` is applied as a ``DEPOLARIZE1`` channel to the shuttled qubits.
    """
    avg_shuttles_per_qubit: int
    shuttled_qubits: list[int]
    idle_err: float = 0.0  # DEPOLARIZE1 error applied to shuttled qubits


@dataclass
class MRSpec:
    name: str  # one of 'init', 'measure'
    X_qubits: list[int]
    Z_qubits: list[int]


@dataclass
class GateSpec:
    name: str  # one of 'H', 'CX', 'CZ'
    qubits: list[int]


@dataclass
class CycleLayer:
    """Specifies a single cycle layer containing several instructions."""
    instructions: list

    def get_used_qubits(self) -> set[int]:
        used_qubits = set()
        for instruction in self.instructions:
            if isinstance(instruction, MRSpec):
                used_qubits.update(instruction.X_qubits)
                used_qubits.update(instruction.Z_qubits)
            elif isinstance(instruction, GateSpec):
                used_qubits.update(instruction.qubits)
            elif isinstance(instruction, BlockShuttleSpec):
                used_qubits.update(instruction.shuttled_qubits)
        return used_qubits
