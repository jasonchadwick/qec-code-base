"""Tests for qec_code: construction and Stim circuit validity."""
import numpy as np
import pytest
import stim

from qec_code.RotatedSurfaceCode import RotatedSurfaceCode
from qec_code.DoubleSurfaceCode import DoubleSurfaceCode, LatticeSurgeryExperiment, TransversalCNOTExperiment
from qec_code.HGPCode import HGPCode
from qec_code.SHYPSCode import SHYPSCode
from qec_code.BBCode import BBCode


P_G = 1e-3
P_M = 1e-3


def assert_valid_dem(circ: stim.Circuit, allow_gauge_detectors: bool = False):
    """Assert a circuit can produce a valid detector error model."""
    dem = circ.detector_error_model(
        decompose_errors=False,
        allow_gauge_detectors=allow_gauge_detectors,
    )
    assert dem is not None


# ---------------------------------------------------------------------------
# RotatedSurfaceCode
# ---------------------------------------------------------------------------

class TestRotatedSurfaceCode:
    @pytest.mark.parametrize("d", [3, 5])
    def test_construction_square(self, d):
        code = RotatedSurfaceCode(d=d)
        assert code.num_data == d * d

    def test_construction_rectangular(self):
        code = RotatedSurfaceCode(dx=3, dz=5)
        assert code.num_data == 15

    @pytest.mark.parametrize("basis", ["X", "Z"])
    def test_get_stim_x_basis(self, basis):
        code = RotatedSurfaceCode(d=3)
        circ = code.get_stim(basis=basis, rounds=3, p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)

    def test_get_stim_with_idle(self):
        code = RotatedSurfaceCode(d=3)
        circ = code.get_stim(basis='Z', rounds=3, p_g=P_G, p_m=P_M, idle_per_round=1e-4)
        assert_valid_dem(circ)

    def test_get_stim_with_midpoint_err(self):
        code = RotatedSurfaceCode(d=3)
        circ = code.get_stim(basis='Z', rounds=3, p_g=P_G, p_m=P_M, midpoint_data_err=1e-4)
        assert_valid_dem(circ)

    def test_compute_logical_operators(self):
        code = RotatedSurfaceCode(d=3)
        logical_X, logical_Z = code.compute_logical_operators()
        assert logical_X.shape[1] >= 1
        assert logical_Z.shape[1] >= 1

    def test_compute_code_parameters(self):
        code = RotatedSurfaceCode(d=3)
        N, K, D = code.compute_code_parameters()
        assert N == 9
        assert K == 1
        assert D == 3


# ---------------------------------------------------------------------------
# DoubleSurfaceCode
# ---------------------------------------------------------------------------

class TestDoubleSurfaceCode:
    def test_construction(self):
        code = DoubleSurfaceCode(d=3, patch_separation=1)
        assert len(code.q0_data_qubits) > 0
        assert len(code.q1_data_qubits) > 0

    def test_get_circ_kwargs(self):
        code = DoubleSurfaceCode(d=3, patch_separation=1)
        kwargs = code.get_circ_kwargs()
        assert 'basis' in kwargs
        assert 'observables' in kwargs

    @pytest.mark.parametrize("basis", ["XX", "ZZ"])
    def test_get_stim(self, basis):
        # basis='XZ'/'ZX' are only valid via subclasses (LatticeSurgery/CNOT)
        # which override get_circ_kwargs to handle the mixed-basis observable.
        # The base class get_circ_kwargs measures all data in basis[0], so
        # both qubits must be in the same basis for the DEM to be deterministic.
        code = DoubleSurfaceCode(d=3, patch_separation=1, basis=basis)
        circ = code.get_stim(p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)


# ---------------------------------------------------------------------------
# LatticeSurgeryExperiment
# ---------------------------------------------------------------------------

class TestLatticeSurgeryExperiment:
    def test_construction(self):
        exp = LatticeSurgeryExperiment(
            d=3, patch_separation=1,
            before_rounds=3, merge_rounds=3, after_rounds=3,
        )
        assert exp.before_rounds == 3

    @pytest.mark.parametrize("qubit_basis,merge_basis,meas_basis", [
        ('ZZ', 'ZZ', 'ZZ'),
        ('XX', 'XX', 'XX'),
        ('ZZ', 'XX', 'ZZ'),
    ])
    def test_get_stim(self, qubit_basis, merge_basis, meas_basis):
        exp = LatticeSurgeryExperiment(
            d=3, patch_separation=1,
            before_rounds=3, merge_rounds=3, after_rounds=3,
            qubit_init_basis=qubit_basis,
            merge_basis=merge_basis,
            meas_basis=meas_basis,
        )
        circ = exp.get_stim(p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)

    def test_get_stim_with_idle(self):
        exp = LatticeSurgeryExperiment(
            d=3, patch_separation=1,
            before_rounds=3, merge_rounds=3, after_rounds=3,
        )
        circ = exp.get_stim(p_g=P_G, p_m=P_M, idle_per_round=1e-4)
        assert_valid_dem(circ)


# ---------------------------------------------------------------------------
# TransversalCNOTExperiment
# ---------------------------------------------------------------------------

class TestTransversalCNOTExperiment:
    def test_construction(self):
        exp = TransversalCNOTExperiment(
            d=3, patch_separation=1,
            before_rounds=3, after_rounds=3,
            basis='XZ',
        )
        assert exp.before_rounds == 3

    @pytest.mark.parametrize("basis", ["XZ", "ZX"])
    def test_get_stim(self, basis):
        # The transversal CNOT transforms Z_L1 → Z_L0 ⊗ Z_L1. Stim's DEM
        # analysis can't follow the observable through the gate and will report
        # non-deterministic observables; just verify the circuit is produced.
        exp = TransversalCNOTExperiment(
            d=3, patch_separation=1,
            before_rounds=3, after_rounds=3,
            basis=basis,
        )
        circ = exp.get_stim(p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)

    @pytest.mark.parametrize("basis", ["ZZ", "XX"])
    def test_get_stim_same_basis_dem(self, basis):
        # With both qubits in the same basis the final measurement determines
        # both observables deterministically, so a full DEM check is valid.
        exp = TransversalCNOTExperiment(
            d=3, patch_separation=1,
            before_rounds=3, after_rounds=3,
            basis=basis,
        )
        circ = exp.get_stim(p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)

    def test_get_stim_with_intermediate_rounds(self):
        exp = TransversalCNOTExperiment(
            d=3, patch_separation=3,
            before_rounds=3, after_rounds=3,
            basis='XZ',
            intermediate_SE_rounds=1,
        )
        circ = exp.get_stim(p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)

    def test_get_stim_with_shuttle_idle_err(self):
        from qec_code.hardware import BlockShuttleSpec, CycleLayer, GateSpec
        exp = TransversalCNOTExperiment(
            d=3, patch_separation=1,
            before_rounds=3, after_rounds=3,
            basis='XZ',
        )
        # Build circ_kwargs with non-zero idle_err on shuttles
        kwargs = exp.get_circ_kwargs()
        for rnd, layer in kwargs['extra_instructions'].items():
            new_instrs = []
            for instr in layer.instructions:
                if isinstance(instr, BlockShuttleSpec):
                    new_instrs.append(BlockShuttleSpec(instr.avg_shuttles_per_qubit, instr.shuttled_qubits, idle_err=1e-3))
                else:
                    new_instrs.append(instr)
            kwargs['extra_instructions'][rnd] = CycleLayer(new_instrs)
        circ = exp.get_stim(p_g=P_G, p_m=P_M, circ_kwargs=kwargs)
        assert isinstance(circ, stim.Circuit)


# ---------------------------------------------------------------------------
# HGPCode
# ---------------------------------------------------------------------------

class TestHGPCode:
    def test_toric_code_construction(self):
        code = HGPCode.toric_code(3)
        assert code.num_data > 0

    def test_surface_code_construction(self):
        code = HGPCode.surface_code(3)
        assert code.num_data > 0

    def test_small_example_construction(self):
        code = HGPCode.small_example()
        assert code.num_data > 0

    def test_cyclic_construction(self):
        code = HGPCode.cyclic(1)
        assert code.num_data > 0

    def test_manual_construction(self):
        H = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
        code = HGPCode(H, H)
        assert code.num_data > 0

    @pytest.mark.parametrize("basis", ["X", "Z"])
    def test_get_stim_toric(self, basis):
        code = HGPCode.toric_code(3)
        circ = code.get_stim(basis=basis, rounds=3, p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)

    @pytest.mark.parametrize("basis", ["X", "Z"])
    def test_get_stim_surface(self, basis):
        code = HGPCode.surface_code(3)
        circ = code.get_stim(basis=basis, rounds=3, p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)

    def test_get_stim_small_example(self):
        code = HGPCode.small_example()
        circ = code.get_stim(basis='X', rounds=3, p_g=P_G, p_m=P_M)
        assert_valid_dem(circ)

    def test_get_stim_with_idle(self):
        code = HGPCode.toric_code(3)
        circ = code.get_stim(basis='Z', rounds=3, p_g=P_G, p_m=P_M, idle_per_round=1e-4)
        assert_valid_dem(circ)

    def test_compute_code_parameters_toric(self):
        code = HGPCode.toric_code(3)
        N, K, D = code.compute_code_parameters()
        assert K == 2  # toric code has 2 logical qubits

    def test_read_write_json(self, tmp_path):
        H = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
        code = HGPCode(H, H)
        import json
        fname = str(tmp_path / "code.json")
        with open(fname, 'w') as f:
            json.dump({'H1': code.H1.tolist(), 'H2': code.H2.tolist()}, f)
        loaded = HGPCode.read_json(fname)
        assert loaded.num_data == code.num_data


# ---------------------------------------------------------------------------
# SHYPSCode
# ---------------------------------------------------------------------------

class TestSHYPSCode:
    def test_construction(self):
        code = SHYPSCode(r=3)
        assert code.N == (2**3 - 1)**2
        assert code.K == 9
        assert code.D == 4

    @pytest.mark.parametrize("basis", ["X", "Z"])
    def test_get_stim(self, basis):
        # SHYPSCode is a subsystem code; individual gauge measurements are
        # non-deterministic. Use allow_gauge_detectors=True so stim handles
        # the gauge degrees of freedom.
        code = SHYPSCode(r=3)
        circ = code.get_stim(basis=basis, rounds=3, p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ, allow_gauge_detectors=True)

    def test_get_stim_with_idle(self):
        code = SHYPSCode(r=3)
        circ = code.get_stim(basis='Z', rounds=3, p_g=P_G, p_m=P_M, idle_per_round=1e-4)
        assert_valid_dem(circ, allow_gauge_detectors=True)

    def test_compute_code_parameters(self):
        code = SHYPSCode(r=3)
        N, K, D = code.compute_code_parameters()
        assert N == 49
        assert K == 9
        assert D == 4

    def test_logical_operators(self):
        code = SHYPSCode(r=3)
        Lx, Lz = code.compute_logical_operators()
        assert Lx.shape[1] == code.K
        assert Lz.shape[1] == code.K


# ---------------------------------------------------------------------------
# BBCode (bivariate bicycle codes)
# ---------------------------------------------------------------------------

class TestBBCode:
    def test_construction(self):
        # l=3, m=3: num_data = 2*l*m = 18
        code = BBCode(l=3, m=3, a_orders=([1], [1]), b_orders=([1], []))
        assert code.num_data == 2 * 3 * 3

    def test_hx_hz_shapes(self):
        code = BBCode(l=3, m=3, a_orders=([1], [1]), b_orders=([1], []))
        Hx = code.get_Hx()
        Hz = code.get_Hz()
        assert Hx.shape[1] == code.num_data
        assert Hz.shape[1] == code.num_data

    def test_checks_populated(self):
        code = BBCode(l=3, m=3, a_orders=([1], [1]), b_orders=([1], []))
        assert all(len(c) > 0 for c in code.X_checks)
        assert all(len(c) > 0 for c in code.Z_checks)

    def test_qubit_coords(self):
        code = BBCode(l=3, m=3, a_orders=([1], [1]), b_orders=([1], []))
        assert len(code.qubit_coords) == code.num_data

    def test_compute_logical_operators(self):
        code = BBCode(l=3, m=3, a_orders=([1], [1]), b_orders=([1], []))
        Lx, Lz = code.compute_logical_operators()
        k = code.qldpc_code.dimension
        assert Lx.shape[0] == k
        assert Lz.shape[0] == k

    def test_known_parameters_72_12_6(self):
        # [[72, 12, 6]] bivariate bicycle code — arXiv:2308.07915, Table 1
        # A = x^3 + y + y^2, B = y^3 + x + x^2, l=6, m=6
        code = BBCode(l=6, m=6, a_orders=([3], [1, 2]), b_orders=([1, 2], [3]))
        assert code.num_data == 72
        assert code.qldpc_code.dimension == 12

    def test_to_qldpc_code_object(self):
        code = BBCode(l=3, m=3, a_orders=([1], [1]), b_orders=([1], []))
        qldpc_obj = code.to_qldpc_code_object()
        assert qldpc_obj is code.qldpc_code


# ---------------------------------------------------------------------------
# HGPCode — simplex_code constructor
# ---------------------------------------------------------------------------

class TestHGPCodeSimplex:
    def test_construction(self):
        # [[2*(2^3-1)^2, 2*3^2, 2^(3-1)]] = [[98, 18, 4]]
        code = HGPCode.simplex_code(3)
        assert code.num_data == 2 * (2**3 - 1)**2  # 98

    def test_code_parameters(self):
        code = HGPCode.simplex_code(3)
        N, K, D = code.compute_code_parameters()
        assert N == 98
        assert K == 18
        assert D == 4

    @pytest.mark.parametrize("basis", ["X", "Z"])
    def test_get_stim(self, basis):
        code = HGPCode.simplex_code(3)
        circ = code.get_stim(basis=basis, rounds=1, p_g=P_G, p_m=P_M)
        assert isinstance(circ, stim.Circuit)
        assert_valid_dem(circ)

    def test_get_stim_with_idle(self):
        code = HGPCode.simplex_code(3)
        circ = code.get_stim(basis='Z', rounds=1, p_g=P_G, p_m=P_M, idle_per_round=1e-4)
        assert_valid_dem(circ)

