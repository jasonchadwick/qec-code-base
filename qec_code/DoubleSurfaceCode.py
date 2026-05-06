import numpy as np
import stim

from qec_code.QECCode import QECCode
from qec_code.hardware import BlockShuttleSpec, MRSpec, CycleLayer, GateSpec
from qec_code.RotatedSurfaceCode import Qubit, DataQubit, MeasureQubit, RotatedSurfaceCode


class DoubleSurfaceCode(RotatedSurfaceCode):
    """
    Two surface code patches represented as a single (asymmetric) surface code.

    A lattice surgery experiment is an asymmetric surface code where we think of
    the two d×d patches on the ends as two logical qubits and the middle section
    as the merge region. If basis is ``'XX'``, then basis_short should be ``'Z'``,
    and vice versa.
    """
    def __init__(self, d: int, patch_separation: int, basis: str = 'XZ', basis_short: str = 'X'):
        if len(basis) != 2:
            raise ValueError("Basis must be a string of length 2, e.g. 'XZ' or 'XX'.")
        if patch_separation < 1:
            raise ValueError("Patch separation must be at least 1 for stabilizers to work properly.")
        self.d = d
        self.patch_separation = patch_separation
        self.basis = basis
        self.basis_short = basis_short
        if basis_short == 'Z':
            super().__init__(dx=d, dz=2*d+patch_separation)
        else:
            super().__init__(dz=d, dx=2*d+patch_separation)

        self.q0_data_qubits: list[DataQubit] = []
        self.q0_ancilla_qubits: list[MeasureQubit] = []
        self.q1_data_qubits: list[DataQubit] = []
        self.q1_ancilla_qubits: list[MeasureQubit] = []
        self.glue_data_qubits: list[DataQubit] = []
        self.glue_ancilla_qubits: list[MeasureQubit] = []

        for q in self.data:
            if q.coords[0] <= 2*d and q.coords[1] <= 2*d:
                self.q0_data_qubits.append(q)
            elif q.coords[0] >= 2*(d+patch_separation) or q.coords[1] >= 2*(d+patch_separation):
                self.q1_data_qubits.append(q)
            else:
                self.glue_data_qubits.append(q)

        short_axis = 0 if self.dx > self.dz else 1
        long_axis = 1 if short_axis == 0 else 0
        for q in self.ancilla:
            q0_overlap = [dq for dq in q.data_qubits if dq in self.q0_data_qubits]
            q1_overlap = [dq for dq in q.data_qubits if dq in self.q1_data_qubits]
            if q.coords[long_axis] < 2*d:
                self.q0_ancilla_qubits.append(q)
            elif (len(q0_overlap) == 2 and q.basis == basis_short):
                self.q0_ancilla_qubits.append(q)
            elif q.coords[long_axis] > 2*(d+patch_separation):
                self.q1_ancilla_qubits.append(q)
            elif (len(q1_overlap) == 2 and q.basis == basis_short):
                self.q1_ancilla_qubits.append(q)
            else:
                self.glue_ancilla_qubits.append(q)

    def get_circ_kwargs(self):
        all_active_qubits = [q.idx for q in self.q0_data_qubits + self.q0_ancilla_qubits + self.q1_data_qubits + self.q1_ancilla_qubits]
        active_qubits_by_round = [set(all_active_qubits) for _ in range(2*self.d + 2)]

        L0_qubits, L1_qubits = self.get_observables()

        return {
            'basis': self.basis[0],
            'observables': [L0_qubits, L1_qubits],
            'active_qubits_by_round': active_qubits_by_round,
        }

    def compute_logical_operators(self):
        """Compute logical operators for the two separate patches."""
        logical_X = np.zeros((self.num_data, 2), dtype=np.int_)
        logical_Z = np.zeros((self.num_data, 2), dtype=np.int_)

        # First patch (q0)
        for q in self.q0_data_qubits:
            if q.coords[0] == self.d:
                logical_X[q.idx, 0] = 1
            if q.coords[1] == self.d:
                logical_Z[q.idx, 0] = 1

        # Second patch (q1)
        for q in self.q1_data_qubits:
            if (self.basis_short == 'X' and q.coords[0] == self.d) or (self.basis_short == 'Z' and q.coords[0] == 3*self.d + 2*self.patch_separation):
                logical_X[q.idx, 1] = 1
            if (self.basis_short == 'Z' and q.coords[1] == self.d) or (self.basis_short == 'X' and q.coords[1] == 3*self.d + 2*self.patch_separation):
                logical_Z[q.idx, 1] = 1

        return logical_X, logical_Z

    def get_observables(self, basis: str | None = None) -> tuple[list[int], list[int]]:
        if basis is None:
            basis = self.basis
        logical_X, logical_Z = self.compute_logical_operators()
        o1, o2 = [], []
        if basis[0] == 'X':
            o1 = np.where(logical_X[:, 0])[0].tolist()
        else:
            o1 = np.where(logical_Z[:, 0])[0].tolist()
        if basis[1] == 'X':
            o2 = np.where(logical_X[:, 1])[0].tolist()
        else:
            o2 = np.where(logical_Z[:, 1])[0].tolist()
        return (o1, o2)

    def draw(self, round_idx: int | None = None, show_obs: bool = True):
        """Draw the surface code."""
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        fig, ax = plt.subplots(figsize=(max(self.dx, self.dz), min(self.dx, self.dz)))
        ax.set_xlim(-1, 2*max(self.dx, self.dz)+1)
        ax.set_ylim(-1, 2*min(self.dz, self.dx)+1)
        ax.set_aspect('equal')

        rotate = self.basis_short == 'Z'

        observables_X = self.get_observables('XX')
        observables_Z = self.get_observables('ZZ')

        for q in self.all_qubits:
            if round_idx is not None and q.idx not in self.get_circ_kwargs()['active_qubits_by_round'][round_idx]:
                alpha = 0.2
            else:
                alpha = 1.0
            if rotate:
                coords = (q.coords[1], q.coords[0])
            else:
                coords = q.coords
            if isinstance(q, MeasureQubit):
                color = 'red' if q.basis == 'X' else 'blue'
                rect = patches.Rectangle((coords[1]-0.7, coords[0]-0.7), 1.4, 1.4, linewidth=1, edgecolor=color, facecolor='none', zorder=1, alpha=alpha)
                ax.add_patch(rect)
                ax.text(coords[1], coords[0], str(q.idx), fontsize=8, ha='center', va='center', color=color, zorder=2, alpha=alpha)
            else:
                circle = patches.Circle((coords[1], coords[0]), radius=0.5, linewidth=1, edgecolor='black', facecolor='white', zorder=2, alpha=alpha)
                ax.add_patch(circle)
                ax.text(coords[1], coords[0], str(q.idx), fontsize=8, ha='center', va='center', zorder=3, alpha=alpha)
                if show_obs:
                    if q.idx in observables_X[0] or q.idx in observables_X[1]:
                        ax.plot(coords[1]-0.2, coords[0]+0.2, marker='o', markersize=5, color='red', zorder=4, alpha=alpha)
                    if q.idx in observables_Z[0] or q.idx in observables_Z[1]:
                        ax.plot(coords[1]+0.2, coords[0]+0.2, marker='o', markersize=5, color='blue', zorder=4, alpha=alpha)

        plt.title('red = X basis, blue = Z basis')
        plt.show()

    def get_stim(self, p_g: float, p_m: float, idle_per_round: float = 0.0, midpoint_data_err: float = 0.0, circ_kwargs: dict | None = None) -> stim.Circuit:
        circ = stim.Circuit()

        if circ_kwargs is None:
            circ_kwargs = self.get_circ_kwargs()

        basis = circ_kwargs['basis']
        active_qubits_by_round = circ_kwargs.get('active_qubits_by_round', None)
        rounds = circ_kwargs.get('num_rounds', len(active_qubits_by_round) - 2 if active_qubits_by_round is not None else None)
        if rounds is None:
            raise ValueError("circ_kwargs must provide either 'num_rounds' or 'active_qubits_by_round'")
        observables = circ_kwargs.get('observables', [])
        observable_lookback_indices = circ_kwargs.get('observable_lookback_indices', None)
        extra_instructions = circ_kwargs.get('extra_instructions', {})
        ignore_qubit_detectors_by_round = circ_kwargs.get('ignore_qubit_detectors_by_round', {})
        extra_detector_additions_by_round = circ_kwargs.get('extra_detector_additions_by_round', {})

        if active_qubits_by_round is None:
            all_qubits = set(self.data_indices + self.X_ancilla_indices + self.Z_ancilla_indices)
            active_qubits_by_round = [all_qubits for _ in range(rounds + 2)]

        if observable_lookback_indices is None:
            observable_lookback_indices = [[-1 for _ in obs] for obs in observables]

        all_used_qubits = set()
        for qlist in active_qubits_by_round:
            all_used_qubits |= set(qlist)

        for q in self.all_qubits:
            if q.idx in all_used_qubits:
                circ.append('QUBIT_COORDS', [q.idx], tuple(c/2 for c in q.coords))

        meas_rec = {}

        init_data_qubits = [q for q in self.data_indices if q in active_qubits_by_round[0]]
        if basis == 'Z':
            circ.append('R', init_data_qubits, []) if init_data_qubits else None
        else:
            circ.append('RX', init_data_qubits, []) if init_data_qubits else None

        idle_per_CX_layer = idle_per_round / 4

        for i in range(rounds):
            # Handle extra instructions at the beginning of round
            if i in extra_instructions:
                layer = extra_instructions[i]
                for instr in layer.instructions:
                    if isinstance(instr, MRSpec):
                        active_X_qubits = instr.X_qubits
                        active_Z_qubits = instr.Z_qubits

                        if instr.name == 'init':
                            circ.append('R', active_Z_qubits, []) if active_Z_qubits else None
                            circ.append('RX', active_X_qubits, []) if active_X_qubits else None
                        elif instr.name == 'measure':
                            circ.append('MX', active_X_qubits, p_m) if active_X_qubits else None
                            circ.append('M', active_Z_qubits, p_m) if active_Z_qubits else None
                            for q in active_X_qubits + active_Z_qubits:
                                for qb in meas_rec.keys():
                                    meas_rec[qb] = [m-1 for m in meas_rec[qb]]
                                meas_rec.setdefault(q, []).append(-1)
                            # Add detectors for data qubits whose full stabilizer was measured
                            ancillae = []
                            for q in active_X_qubits + active_Z_qubits:
                                q_basis = 'X' if q in active_X_qubits else 'Z'
                                if q in self.X_ancilla_indices + self.Z_ancilla_indices:
                                    raise ValueError("Ancilla qubits should not be measured in extra instructions.")
                                for check_idx, checked_qs in enumerate(self.X_checks if q_basis == 'X' else self.Z_checks):
                                    if q in checked_qs:
                                        ancilla_idx = (self.X_ancilla_indices[check_idx] if q_basis == 'X' else self.Z_ancilla_indices[check_idx])
                                        if ancilla_idx not in [a[0] for a in ancillae]:
                                            ancillae.append((ancilla_idx, checked_qs, q_basis))
                            for ancilla_idx, checked_qs, q_basis in ancillae:
                                if all((q is None or q in active_X_qubits + active_Z_qubits) for q in checked_qs):
                                    detector_qubits = [ancilla_idx] + [q for q in checked_qs if q in meas_rec]
                                    circ.append('DETECTOR', [stim.target_rec(meas_rec[q][-1]) for q in detector_qubits], (ancilla_idx, i))

                    elif isinstance(instr, GateSpec):
                        active_qubits = instr.qubits
                        if instr.name == 'CX' and len(active_qubits) >= 2:
                            circ.append('CX', active_qubits, [])
                            circ.append('DEPOLARIZE2', active_qubits, p_g)

                    elif isinstance(instr, BlockShuttleSpec):
                        active_qubits = instr.shuttled_qubits
                        if active_qubits and instr.idle_err:
                            circ.append('DEPOLARIZE1', active_qubits, instr.idle_err)

            active_data_qubits = [q for q in self.data_indices if q in active_qubits_by_round[i+1]]
            if midpoint_data_err:
                circ.append('DEPOLARIZE1', active_data_qubits, midpoint_data_err)

            active_X_ancillas = [q for q in self.X_ancilla_indices if q in active_qubits_by_round[i+1]]
            active_Z_ancillas = [q for q in self.Z_ancilla_indices if q in active_qubits_by_round[i+1]]

            circ.append('RX', active_X_ancillas, []) if active_X_ancillas else None
            circ.append('R', active_Z_ancillas, []) if active_Z_ancillas else None

            for layer in self.check_cx_layers:
                if idle_per_CX_layer:
                    all_active_qubits = active_data_qubits + active_X_ancillas + active_Z_ancillas
                    circ.append('DEPOLARIZE1', all_active_qubits, idle_per_CX_layer)

                active_cx_pairs = []
                for qa, qb in layer:
                    if qa in active_qubits_by_round[i+1] and qb in active_qubits_by_round[i+1]:
                        active_cx_pairs.extend([qa, qb])

                circ.append('CX', active_cx_pairs, []) if active_cx_pairs else None
                circ.append('DEPOLARIZE2', active_cx_pairs, p_g) if active_cx_pairs else None
                circ.append('TICK')

            circ.append('MX', active_X_ancillas, p_m) if active_X_ancillas else None
            for q in active_X_ancillas:
                for qb in meas_rec.keys():
                    meas_rec[qb] = [m-1 for m in meas_rec[qb]]
                meas_rec.setdefault(q, []).append(-1)

            circ.append('M', active_Z_ancillas, p_m) if active_Z_ancillas else None
            for q in active_Z_ancillas:
                for qb in meas_rec.keys():
                    meas_rec[qb] = [m-1 for m in meas_rec[qb]]
                meas_rec.setdefault(q, []).append(-1)

            ignore_ancillas = ignore_qubit_detectors_by_round.get(i, set())
            for stab_idx, stab in enumerate(self.X_checks if basis == 'X' else self.Z_checks):
                ancilla_idx = (self.X_ancilla_indices[stab_idx] if basis == 'X' else self.Z_ancilla_indices[stab_idx])

                if ancilla_idx not in active_qubits_by_round[i+1] or ancilla_idx in ignore_ancillas:
                    continue
                if ancilla_idx not in meas_rec:
                    continue

                if i == 0:
                    circ.append('DETECTOR', stim.target_rec(meas_rec[ancilla_idx][-1]), (stab_idx if basis == 'X' else stab_idx + len(self.X_checks), i))
                else:
                    if len(meas_rec[ancilla_idx]) >= 2:
                        detector_targets = [stim.target_rec(meas_rec[ancilla_idx][-1]), stim.target_rec(meas_rec[ancilla_idx][-2])]
                        if i in extra_detector_additions_by_round and ancilla_idx in extra_detector_additions_by_round[i]:
                            for extra_q in extra_detector_additions_by_round[i][ancilla_idx]:
                                if extra_q in meas_rec:
                                    detector_targets.append(stim.target_rec(meas_rec[extra_q][-1]))
                        circ.append('DETECTOR', detector_targets, (stab_idx if basis == 'X' else stab_idx + len(self.X_checks), i))

        # Final data qubit measurements
        final_active_data_qubits = [q for q in self.data_indices if q in active_qubits_by_round[-1]]
        if basis == 'X':
            circ.append('MX', final_active_data_qubits, p_m) if final_active_data_qubits else None
        else:
            circ.append('M', final_active_data_qubits, p_m) if final_active_data_qubits else None

        for q in final_active_data_qubits:
            for qb in meas_rec.keys():
                meas_rec[qb] = [m-1 for m in meas_rec[qb]]
            meas_rec.setdefault(q, []).append(-1)

        # Final detectors
        for stab_idx, stab in enumerate(self.X_checks if basis == 'X' else self.Z_checks):
            ancilla_idx = (self.X_ancilla_indices[stab_idx] if basis == 'X' else self.Z_ancilla_indices[stab_idx])

            if ancilla_idx not in active_qubits_by_round[-1]:
                continue

            active_stab_data = [q for q in stab if q in active_qubits_by_round[-1]]
            if ancilla_idx in meas_rec and active_stab_data:
                detector_qubits = [ancilla_idx] + active_stab_data
                circ.append('DETECTOR', [stim.target_rec(meas_rec[q][-1]) for q in detector_qubits], (stab_idx if basis == 'X' else stab_idx + len(self.X_checks), rounds))

        for i, obs in enumerate(observables):
            obs_targets = []
            for j, q in enumerate(obs):
                if q in meas_rec:
                    lookback_idx = observable_lookback_indices[i][j] if j < len(observable_lookback_indices[i]) else -1
                    if abs(lookback_idx) <= len(meas_rec[q]):
                        obs_targets.append(stim.target_rec(meas_rec[q][lookback_idx]))
            if obs_targets:
                circ.append('OBSERVABLE_INCLUDE', obs_targets, i)

        return circ


class LatticeSurgeryExperiment(DoubleSurfaceCode):
    """
    A lattice surgery experiment using two DoubleSurfaceCode patches.

    Two logical qubits are merged into a single surface code patch and then
    split again, enabling joint measurements and logical gates.
    """
    def __init__(
            self,
            d: int,
            patch_separation: int,
            before_rounds: int,
            merge_rounds: int,
            after_rounds: int,
            qubit_init_basis: str = 'ZZ',
            merge_basis: str = 'ZZ',
            meas_basis: str = 'ZZ',
        ):
        assert len(qubit_init_basis) == 2 and len(meas_basis) == 2, "Basis strings must be of length 2, e.g. 'ZZ' or 'XX'."
        assert qubit_init_basis[0] == qubit_init_basis[1], "Initial basis must be the same for both qubits, e.g. 'ZZ' or 'XX'."
        assert meas_basis[0] == meas_basis[1], "Measurement basis must be the same for both qubits, e.g. 'ZZ' or 'XX'."

        super().__init__(d=d, patch_separation=patch_separation, basis=qubit_init_basis, basis_short=('Z' if merge_basis[0] == 'X' else 'X'))
        self.before_rounds = before_rounds
        self.merge_rounds = merge_rounds
        self.after_rounds = after_rounds
        self.qubit_init_basis = qubit_init_basis
        self.merge_basis = merge_basis
        self.meas_basis = meas_basis

    def get_circ_kwargs(self, only_qubit_observables: bool = False):
        all_patch_qubits = [q.idx for q in self.q0_data_qubits + self.q0_ancilla_qubits + self.q1_data_qubits + self.q1_ancilla_qubits]
        all_possible_qubits = [q.idx for q in self.all_qubits]

        X0_qubits, X1_qubits = self.get_observables('XX')
        Z0_qubits, Z1_qubits = self.get_observables('ZZ')
        L0_meas_qubits = X0_qubits if self.meas_basis[0] == 'X' else Z0_qubits
        L1_meas_qubits = X1_qubits if self.meas_basis[1] == 'X' else Z1_qubits
        measurement_product_ancillae = [
            q.idx for q in (
                self.q0_ancilla_qubits + self.glue_ancilla_qubits + self.q1_ancilla_qubits
            ) if q.basis == self.merge_basis[0]
              and ((self.basis_short == 'Z' and self.d < q.coords[0] < 3*self.d + 2*self.patch_separation)
                    or (self.basis_short == 'X' and self.d < q.coords[1] < 3*self.d + 2*self.patch_separation))
        ]
        glue_data_indices = [q.idx for q in self.glue_data_qubits if (self.merge_basis[0] == 'X' and q.coords[1] == self.d) or (self.merge_basis[0] == 'Z' and q.coords[0] == self.d)]

        if only_qubit_observables:
            assert self.qubit_init_basis == self.meas_basis, "only_qubit_observables is only supported when qubit_init_basis == meas_basis."
            observables = [L0_meas_qubits, L1_meas_qubits]
        if self.qubit_init_basis == self.merge_basis == self.meas_basis:
            observables = [L0_meas_qubits, L1_meas_qubits, measurement_product_ancillae]
            observable_lookback_indices = [[-1]*len(L0_meas_qubits), [-1]*len(L1_meas_qubits), [(-1 if anc in [q.idx for q in self.glue_ancilla_qubits] else -self.after_rounds-1) for anc in measurement_product_ancillae]]
        elif self.qubit_init_basis == self.meas_basis:
            observables = [L0_meas_qubits + L1_meas_qubits + glue_data_indices]
            observable_lookback_indices = [[-1]*len(L0_meas_qubits) + [-1]*len(L1_meas_qubits) + [-1]*len(glue_data_indices)]
        elif self.merge_basis == self.meas_basis:
            observables = [L0_meas_qubits + L1_meas_qubits + measurement_product_ancillae]
            observable_lookback_indices = [[-1]*len(L0_meas_qubits) + [-1]*len(L1_meas_qubits) + [(-1 if anc in [q.idx for q in self.glue_ancilla_qubits] else -self.after_rounds-1) for anc in measurement_product_ancillae]]
        else:
            raise ValueError(f'No deterministic observable can be defined. Init basis: {self.qubit_init_basis}, merge basis: {self.merge_basis}, meas basis: {self.meas_basis}.')

        active_qubits_by_round = [set(all_patch_qubits) for _ in range(1 + self.before_rounds)]
        active_qubits_by_round += [set(all_possible_qubits) for _ in range(self.merge_rounds)]
        active_qubits_by_round += [set(all_patch_qubits) for _ in range(self.after_rounds + 1)]

        ignore_qubit_detectors_by_round = {self.before_rounds:
            set(q.idx for q in self.glue_ancilla_qubits if q.basis == self.merge_basis[0])
        }

        if self.merge_basis[0] == 'X':
            X_qubits = []
            Z_qubits = [q.idx for q in self.glue_data_qubits]
        else:
            X_qubits = [q.idx for q in self.glue_data_qubits]
            Z_qubits = []
        extra_instructions = {
            self.before_rounds: CycleLayer(
                [MRSpec('init', X_qubits, Z_qubits)]
            ),
            self.before_rounds + self.merge_rounds: CycleLayer(
                [MRSpec('measure', X_qubits, Z_qubits)]
            )
        }

        weight_two_stabs = []
        for q in self.q0_ancilla_qubits + self.q1_ancilla_qubits:
            if q.basis != self.merge_basis[0]:
                overlap = [dq for dq in q.data_qubits if dq in self.glue_data_qubits]
                if len(overlap) == 2:
                    weight_two_stabs.append((q, overlap))
        extra_detector_additions_by_round = {
            self.before_rounds + self.merge_rounds: {
                q.idx: [dq.idx for dq in overlap] for q, overlap in weight_two_stabs
            }
        }

        return {
            'basis': self.qubit_init_basis[0],
            'num_rounds': self.before_rounds + self.merge_rounds + self.after_rounds,
            'observables': observables,
            'observable_lookback_indices': observable_lookback_indices,
            'active_qubits_by_round': active_qubits_by_round,
            'ignore_qubit_detectors_by_round': ignore_qubit_detectors_by_round,
            'extra_instructions': extra_instructions,
            'extra_detector_additions_by_round': extra_detector_additions_by_round
        }


class TransversalCNOTExperiment(DoubleSurfaceCode):
    """
    A transversal CNOT experiment using two DoubleSurfaceCode patches.

    The qubit 0 data qubits are shuttled to interact with qubit 1 data qubits.
    ``idle_err`` on the ``BlockShuttleSpec`` objects in the generated
    ``extra_instructions`` controls how much DEPOLARIZE1 noise to apply during
    the shuttle steps.
    """
    def __init__(self, d: int, patch_separation: int, before_rounds: int, after_rounds: int, basis: str, intermediate_SE_rounds: int = 0):
        if patch_separation % 2 == 0:
            raise ValueError("Patch separation must be odd to ensure proper stabilizer configuration.")
        super().__init__(d=d, patch_separation=patch_separation, basis=basis, basis_short='Z')
        self.before_rounds = before_rounds
        self.after_rounds = after_rounds
        self.intermediate_SE_rounds = intermediate_SE_rounds

    def get_circ_kwargs(self):
        all_active_qubits = [q.idx for q in self.q0_data_qubits + self.q0_ancilla_qubits + self.q1_data_qubits + self.q1_ancilla_qubits]
        active_qubits_by_round = [set(all_active_qubits) for _ in range(2 + self.before_rounds + self.after_rounds + 2*self.intermediate_SE_rounds)]

        if self.intermediate_SE_rounds == 0:
            extra_instructions = {
                self.before_rounds: CycleLayer([
                    BlockShuttleSpec(self.d + self.patch_separation, [q.idx for q in self.q0_data_qubits]),
                    GateSpec('CX', [q for pair in zip([q.idx for q in self.q0_data_qubits], [q.idx for q in self.q1_data_qubits]) for q in pair]),
                    BlockShuttleSpec(self.d + self.patch_separation, [q.idx for q in self.q0_data_qubits])
                ])
            }
        else:
            num_shuttle_intervals = self.intermediate_SE_rounds + 1
            shuttles_per_interval = (self.d + self.patch_separation) // num_shuttle_intervals
            extra_instructions = {}
            for i in range(num_shuttle_intervals):
                round_idx = self.before_rounds + i
                extra_instructions[round_idx] = CycleLayer([
                    BlockShuttleSpec(shuttles_per_interval, [q.idx for q in self.q0_data_qubits])
                ])
            extra_instructions[self.before_rounds + self.intermediate_SE_rounds] = CycleLayer([
                GateSpec('CX', [q for pair in zip([q.idx for q in self.q0_data_qubits], [q.idx for q in self.q1_data_qubits]) for q in pair])
            ])
            for i in range(num_shuttle_intervals):
                round_idx = self.before_rounds + self.intermediate_SE_rounds + i + 1
                extra_instructions[round_idx] = CycleLayer([
                    BlockShuttleSpec(shuttles_per_interval, [q.idx for q in self.q0_data_qubits])
                ])

        L0_qubits, L1_qubits = self.get_observables()

        return {
            'basis': self.basis[0],
            'num_rounds': self.before_rounds + self.after_rounds + 2*self.intermediate_SE_rounds,
            'observables': [L0_qubits, L1_qubits],
            'active_qubits_by_round': active_qubits_by_round,
            'extra_instructions': extra_instructions,
        }
