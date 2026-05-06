"""Adapted from BP-OSD code at github.com/viszlai/gbstim"""

import pathlib
import numpy as np
from scipy.sparse import csc_matrix
from sinter import CompiledDecoder, Decoder
from stim import DetectorErrorModel
import stim
import math
from typing import Any

from beliefmatching import detector_error_model_to_check_matrices, DemMatrices
from ldpc import BeliefFindDecoder
from ldpc.bplsd_decoder import BpLsdDecoder
from ldpc.bposd_decoder import BpOsdDecoder
# from qldpc.decoders import SequentialSinterDecoder
# import tesseract_decoder
import quits
from quits.decoder import sliding_window_circuit_mem
from scipy.sparse import csr_matrix

from qec_code.QECCode import QECCode

class CompiledDummyDecoder(CompiledDecoder):
    def __init__(self, dem: DetectorErrorModel):
        self.check_matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)

    def decode_shots_bit_packed(self, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        return np.zeros((bit_packed_detection_event_data.shape[0], math.ceil(self.check_matrices.observables_matrix.shape[0] / 8)), dtype=np.uint8)

class DummyDecoder(Decoder):
    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledDecoder:
        return CompiledDummyDecoder(dem)
    
    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()

class CompiledBPOSD(CompiledDecoder):

    def __init__(self, check_matrices, decoder):
        self.check_matrices = check_matrices
        self.decoder = decoder

    def decode_shots_bit_packed(self, 
                                bit_packed_detection_event_data: np.ndarray
                               ) -> np.ndarray:
        obs_flip_data = []
        for shot_data in bit_packed_detection_event_data:
            unpacked_data = np.unpackbits(shot_data, bitorder='little', count=self.check_matrices.check_matrix.shape[0])
            pred_errors = self.decoder.decode(unpacked_data)
            obs_pred = (self.check_matrices.observables_matrix @ pred_errors) % 2
            obs_flip_data.append(np.packbits(obs_pred, bitorder='little'))

        return np.array(obs_flip_data, dtype=np.uint8)

class BPOSD(Decoder):

    def __init__(self, **kwargs):
        self.decoder_kwargs = kwargs

    def compile_decoder_for_dem(self, 
                                dem: DetectorErrorModel
                               ) -> CompiledDecoder:
        check_matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
        decoder = BpOsdDecoder(check_matrices.check_matrix, channel_probs=check_matrices.priors, **self.decoder_kwargs)
        return CompiledBPOSD(check_matrices, decoder)
    
    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()
    
class BPLSD(Decoder):
    def __init__(self, **kwargs):
        self.decoder_kwargs = kwargs

    def compile_decoder_for_dem(self, 
                                dem: DetectorErrorModel
                               ) -> CompiledDecoder:
        check_matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
        decoder = BpLsdDecoder(check_matrices.check_matrix, channel_probs=check_matrices.priors, **self.decoder_kwargs)
        return CompiledBPOSD(check_matrices, decoder)

    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()

class BeliefFind(Decoder):
    def __init__(self, **kwargs):
        self.decoder_kwargs = kwargs

    def compile_decoder_for_dem(self, 
                                dem: DetectorErrorModel
                               ) -> CompiledDecoder:
        check_matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
        decoder = BeliefFindDecoder(check_matrices.check_matrix, channel_probs=check_matrices.priors, **self.decoder_kwargs)
        return CompiledBPOSD(check_matrices, decoder)

    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()

class CompiledCSSWindowBPOSD(CompiledDecoder):
    
    def __init__(self, num_dets, num_obs, z_decoder_schedule, x_decoder_schedule):
        self.num_dets = num_dets
        self.num_obs = num_obs
        self.z_decoder_schedule = z_decoder_schedule
        self.x_decoder_schedule = x_decoder_schedule
    
    def decode_shots_bit_packed(self, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        obs_flip_data = []
        for shot_idx, shot_data in enumerate(bit_packed_detection_event_data):
            obs_pred = np.zeros(self.num_obs, dtype=np.uint8)
            unpacked_data = np.unpackbits(shot_data, bitorder='little', count=self.num_dets)
            
            if shot_idx == 0:  # Debug first shot only
                pass
                # print(f"DEBUG: Shot {shot_idx}: initial syndrome has {np.count_nonzero(unpacked_data)} nonzero detectors")
            
            # Merge Z and X schedules and process in temporal order
            all_schedules = []
            for t, schedule_data in self.z_decoder_schedule.items():
                all_schedules.append((t, 'z', schedule_data))
            for t, schedule_data in self.x_decoder_schedule.items():
                all_schedules.append((t, 'x', schedule_data))
            
            # Sort by time to process windows in chronological order
            all_schedules.sort(key=lambda x: x[0])
            
            if shot_idx == 0:
                pass
                # print(f"DEBUG: Processing {len(all_schedules)} windows in temporal order")
            
            for window_idx, (t, decoder_type, (decoder, det_map, error_map, commit_until)) in enumerate(all_schedules):
                window = np.zeros(len(det_map), dtype=np.uint8)
                for det, idx in det_map.items():
                    window[idx] = unpacked_data[det]
                
                if shot_idx == 0:
                    pass
                    # print(f"DEBUG: Window {window_idx} ({decoder_type} at t={t}): syndrome weight {np.count_nonzero(window)}")
                
                pred_errors = decoder.decode(window)
                
                if shot_idx == 0:
                    pass
                    # print(f"DEBUG: Window {window_idx}: predicted {np.count_nonzero(pred_errors)} errors")
                
                applied_corrections = 0
                for i, err in enumerate(pred_errors):
                    error_t, dets, obs = error_map[i]
                    if error_t < commit_until:
                        applied_corrections += err
                        for det in dets:
                            unpacked_data[det] ^= err
                        for ob in obs:
                            obs_pred[ob] ^= err
                
                if shot_idx == 0:
                    pass
                    # print(f"DEBUG: Window {window_idx}: applied {applied_corrections} corrections (commit_until={commit_until})")
                    pass
                    # print(f"DEBUG: Remaining syndrome weight: {np.count_nonzero(unpacked_data)}")
            
            if shot_idx == 0:
                pass
                # print(f"DEBUG: Final logical predictions: {np.count_nonzero(obs_pred)} flipped observables")
            
            obs_flip_data.append(np.packbits(obs_pred, bitorder='little'))
        
        return np.array(obs_flip_data)
            
class CSSWindowBPOSD(Decoder):

    def __init__(self, window_size, stride, x_det_coords: dict[int, tuple[int, ...]], z_det_coords: dict[int, tuple[int, ...]], use_LSD: bool = False, **kwargs):
        self.window_size = window_size
        self.stride = stride
        self.use_LSD = use_LSD
        self.decoder_kwargs = kwargs
        self.x_det_coords = x_det_coords
        self.z_det_coords = z_det_coords
    
    def dicts_to_matrix(self, dicts, t0):
        det_list = []
        det_map = {}
        error_map = {}
        priors = []
        row_idx = []
        col_idx = []
        i = 0
        for j, d in enumerate(dicts):
            for dets, (obs, prior) in d.items():
                error_map[i] = (t0 + j, list(dets), list(obs))
                priors += [prior]
                for det in dets:
                    if not det in det_list:
                        det_map[det] = len(det_list)
                        det_list += [det]
                    row_idx += [det_map[det]]
                    col_idx += [i]
                i += 1
        
        return csc_matrix((np.ones(len(row_idx)), (row_idx, col_idx)), shape=(len(det_map.keys()), len(error_map.keys()))), priors, det_map, error_map

    def sparse_dem_to_checks(self, dem, w, stride):
        x_errors = {} 
        z_errors = {}
        if any(x - int(x) != 0 for coords in dem.get_detector_coordinates().values() for x in coords):
            raise ValueError("Detector coordinates must be integers")
        det_coords = {k:tuple(int(x) for x in val) for k,val in dem.get_detector_coordinates().items()}
        for instr in dem.flattened():
            if instr.type == 'error':
                x_dets = []
                z_dets = []
                obs = []
                for targ in instr.targets_copy():
                    if targ.is_relative_detector_id():
                        if det_coords[targ.val][:-1] in self.x_det_coords.values():
                            x_dets += [targ.val]
                        elif det_coords[targ.val][:-1] in self.z_det_coords.values():
                            z_dets += [targ.val]
                        else:
                            raise ValueError(f"Detector {targ.val} (coords {det_coords[targ.val]}) not in x or z detector coordinates")
                    elif targ.is_logical_observable_id():
                        obs += [targ.val]
                prior = instr.args_copy()[0]
                if len(z_dets):
                    z_t = int(min(map(lambda det_id: det_coords[det_id][-1], z_dets)))
                    z_sig = tuple(sorted(z_dets))
                    obs_sig = tuple(sorted(obs))
                    if not z_t in x_errors:
                        x_errors[z_t] = {}
                    if z_sig in x_errors[z_t]:
                        x_errors[z_t][z_sig] = (x_errors[z_t][z_sig][0], x_errors[z_t][z_sig][1] + prior)
                    else:
                        x_errors[z_t][z_sig] = (obs_sig, prior) # Assume Z obs tracking
                if len(x_dets):
                    x_t = int(min(map(lambda det_id: det_coords[det_id][-1], x_dets)))
                    x_sig = tuple(sorted(x_dets))
                    if not x_t in z_errors:
                        z_errors[x_t] = {}
                    if x_sig in z_errors[x_t]:
                        z_errors[x_t][x_sig] = (z_errors[x_t][x_sig][0], z_errors[x_t][x_sig][1] + prior)
                    else:
                        z_errors[x_t][x_sig] = ((), prior)
        z_window_checks = {}
        x_window_checks = {}
        if x_errors:
            z_ub = max(x_errors.keys())
            for t in range(min(x_errors.keys()), z_ub + 1, stride):
                w_size = w if t + w <= z_ub + 1 else z_ub + 1 - t
                window_dicts = []
                for i in range(w_size):
                    if t + i in x_errors:
                        window_dicts.append(x_errors[t + i])
                    else:
                        window_dicts.append({})
                z_window_checks[t] = self.dicts_to_matrix(window_dicts, t)
        if z_errors:
            x_ub = max(z_errors.keys())
            for t in range(min(z_errors.keys()), x_ub + 1, stride):
                w_size = w if t + w <= x_ub + 1 else x_ub + 1 - t
                window_dicts = []
                for i in range(w_size):
                    if t + i in z_errors:
                        window_dicts.append(z_errors[t + i])
                    else:
                        window_dicts.append({})
                x_window_checks[t] = self.dicts_to_matrix(window_dicts, t)
        return z_window_checks, x_window_checks
                    
    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledDecoder:
        z_window_checks, x_window_checks = self.sparse_dem_to_checks(dem, self.window_size, self.stride)
        z_decoder_schedule = {}
        x_decoder_schedule = {}
        
        # print(f"DEBUG: Found {len(z_window_checks)} Z windows and {len(x_window_checks)} X windows")
        # print(f"DEBUG: Z window times: {list(z_window_checks.keys())}")
        # print(f"DEBUG: X window times: {list(x_window_checks.keys())}")
        
        for t, (check_mat, priors, det_map, error_map) in z_window_checks.items():
            # print(f"DEBUG: Z window at t={t}: check_mat shape={check_mat.shape}, {len(det_map)} detectors, {len(error_map)} errors")
            if self.use_LSD:
                decoder = BpLsdDecoder(check_mat, channel_probs=priors, **self.decoder_kwargs)
            else:
                decoder = BpOsdDecoder(check_mat, channel_probs=priors, **self.decoder_kwargs)
            z_decoder_schedule[t] = (decoder, det_map, error_map, t + self.stride)
        for t, (check_mat, priors, det_map, error_map) in x_window_checks.items():
            # print(f"DEBUG: X window at t={t}: check_mat shape={check_mat.shape}, {len(det_map)} detectors, {len(error_map)} errors")
            if self.use_LSD:
                decoder = BpLsdDecoder(check_mat, channel_probs=priors, **self.decoder_kwargs)
            else:
                decoder = BpOsdDecoder(check_mat, channel_probs=priors, **self.decoder_kwargs)
            x_decoder_schedule[t] = (decoder, det_map, error_map, t + self.stride)
        return CompiledCSSWindowBPOSD(dem.num_detectors, dem.num_observables, z_decoder_schedule, x_decoder_schedule)
        

    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()
    
class CompiledSlidingWindowQuitsDecoder(CompiledDecoder):
    def __init__(
            self,
            circuit: stim.Circuit,
            check_matrices: DemMatrices,
            method: str,
            decoder_option_dict: dict[str, Any],
            W: int,
            F: int,
        ):
        self.circuit = circuit
        self.check_matrices = check_matrices
        if method == 'bposd':
            self.decoder = BpOsdDecoder
        elif method == 'bplsd':
            self.decoder = BpLsdDecoder
        else:
            raise ValueError(f"Unknown method {method}")
        self.decoder_option_dict = decoder_option_dict
        self.W = W
        self.F = F

    def decode_shots_bit_packed(self, 
                                bit_packed_detection_event_data: np.ndarray
                               ) -> np.ndarray:
        obs_pred = sliding_window_circuit_mem(
            np.unpackbits(bit_packed_detection_event_data, axis=1, bitorder='little', count=self.check_matrices.check_matrix.shape[0]),
            self.circuit,
            self.check_matrices.check_matrix,
            self.check_matrices.observables_matrix,
            self.W, self.F, self.decoder, self.decoder,
            self.decoder_option_dict, self.decoder_option_dict,
            'channel_probs', 'channel_probs',
            'decode', 'decode',
        )
        return np.packbits(obs_pred, axis=1, bitorder='little')
    
    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()

class SlidingWindowQuitsDecoder(Decoder):
    def __init__(
            self,
            circuit: stim.Circuit,
            method: str,
            decoder_option_dict: dict[str, Any],
            W: int,
            F: int,
        ):
        self.circuit = circuit
        self.method = method
        self.decoder_option_dict = decoder_option_dict
        self.W = W
        self.F = F

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledSlidingWindowQuitsDecoder:
        check_matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
        return CompiledSlidingWindowQuitsDecoder(self.circuit, check_matrices, self.method, self.decoder_option_dict, self.W, self.F)
    
    def decode_via_files(self, 
                         *, 
                         num_shots: int, 
                         num_dets: int, 
                         num_obs: int, 
                         dem_path: pathlib.Path, 
                         dets_b8_in_path: pathlib.Path, 
                         obs_predictions_b8_out_path: pathlib.Path, 
                         tmp_dir: pathlib.Path
                        ) -> None:
        raise NotImplementedError()
    
################################################################################
# From quantumgizmos/ldpc
################################################################################

DEFAULT_MAX_BP_ITERS = 30
DEFAULT_BP_METHOD = "minimum_sum"
DEFAULT_OSD_ORDER = 0
DEFAULT_OSD_METHOD = "osd_0"
DEFAULT_DECODINGS = 1
DEFAULT_WINDOW = 3
DEFAULT_COMMIT = 3
DEFAULT_BPOSD_DECODER_ARGS = {
    "max_iter": DEFAULT_MAX_BP_ITERS,
    "bp_method": DEFAULT_BP_METHOD,
    "osd_order": DEFAULT_OSD_ORDER,
    "osd_method": DEFAULT_OSD_METHOD,
}
DEFAULT_LSD_DECODER_ARGS = {
    "max_iter": DEFAULT_MAX_BP_ITERS,
    "bp_method": DEFAULT_BP_METHOD,
    "lsd_order": DEFAULT_OSD_ORDER,
    "lsd_method": DEFAULT_OSD_METHOD,
}

class BaseOverlappingWindowDecoder:
    def __init__(
        self,
        model: stim.DetectorErrorModel,
        decodings: int,
        window: int,
        commit: int,
        num_checks: int,
        **decoder_kwargs,
    ) -> None:
        """A base class for implementing decoders that work on stim circuits using the overlapping window approach.

        Parameters
        ----------

        decodings : int
            The number of decodings blocks the circuit is divided into.
        window : int
            The number of rounds in each decoding block.
        commit : int
            The number of rounds the decoding is committed to.
        """

        self.decodings = decodings
        self.window = window
        self.commit = commit
        self.num_checks = num_checks

        self.dem_matrices = detector_error_model_to_check_matrices(
            model, allow_undecomposed_hyperedges=True
        )
        self.num_detectors = model.num_detectors

        # assert that the number of detectors is a integer multiple of the number of rounds
        rounds = (self.window - self.commit) + self.decodings * self.commit
        if not self.num_detectors % rounds == 0:
            raise ValueError(
                f"The number of detectors must be a multiple of the number of rounds. There are {self.num_detectors} detectors and "
                f"{rounds} rounds."
                "Dem matrices must be decomposed into a number of rounds that is a multiple of the number of detectors."
                f"You expected {self.num_checks * rounds}"
            )

        self.dcm = self._get_dcm()
        self.logical_observables_matrix = self._get_logical_observables_matrix()

    def _get_dcm(self) -> csr_matrix:
        """
        Get the detector check matrix.
        """

        raise NotImplementedError("This method must be implemented by the subclass.")

    def _get_logical_observables_matrix(self):
        """
        Set the logical observables matrix.
        """

        raise NotImplementedError("This method must be implemented by the subclass.")

    def decode(self, syndrome: np.ndarray) -> np.ndarray:
        """Decode a syndrome using the overlapping window approach.


        Parameters
        ----------
        syndrome : np.ndarray
            A single shot of syndrome data. This should be a binary array with a length equal to the
            number of detectors in the `stim.Circuit` or `stim.DetectorErrorModel`. E.g. the syndrome might be
            one row of shot data sampled from a `stim.CompiledDetectorSampler`.

        Returns
        -------
        np.ndarray
            A binary numpy array `predictions` which predicts which observables were flipped.
            Its length is equal to the number of observables in the `stim.Circuit` or `stim.DetectorErrorModel`.
            `predictions[i]` is 1 if the decoder predicts observable `i` was flipped and 0 otherwise.
        """

        corr = self._corr_multiple_rounds(syndrome)
        return (self.logical_observables_matrix @ corr) % 2

    def _corr_multiple_rounds(self, syndrome: np.ndarray) -> np.ndarray:
        """Decode a syndrome using the overlapping window approach.

        Parameters
        ----------
        syndrome : np.ndarray
            A single shot of syndrome data. This should be a binary array with a length equal to the
            number of detectors in the `stim.Circuit` or `stim.DetectorErrorModel`. E.g. the syndrome might be
            one row of shot data sampled from a `stim.CompiledDetectorSampler`.

        Returns
        -------
        np.ndarray
            A binary numpy array `predictions` which predicts which observables were flipped.
            Its length is equal to the number of observables in the `stim.Circuit` or `stim.DetectorErrorModel`.
            `predictions[i]` is 1 if the decoder predicts observable `i` was flipped and 0 otherwise.
        """
        total_corr = np.zeros(self.dcm.shape[1], dtype=np.uint8)
        weights = self._get_weights()

        for decoding in range(self.decodings):
            commit_inds, dec_inds, synd_commit_inds, synd_dec_inds = current_round_inds(
                dcm=self.dcm,
                decoding=decoding,
                window=self.window,
                commit=self.commit,
                num_checks=self.num_checks,
            )

            round_dcm = self.dcm[synd_dec_inds, :]

            decoder = self._get_decoder(decoding, round_dcm, weights)

            corr = decoder.decode(syndrome[synd_dec_inds])

            if decoding != self.decodings - 1:
                # determine the partial correction / commit the correction
                total_corr[commit_inds] += corr[commit_inds]
                # modify syndrome to reflect the correction
                syndrome[synd_dec_inds] ^= round_dcm @ total_corr % 2

            else:
                # This is the final decoding, commit all
                total_corr[dec_inds] += corr[dec_inds]

            # once all shots have been decoded for this round, update the weights
            weights[commit_inds] = self._min_weight

        return total_corr

    def decode_batch(
        self,
        shots: np.ndarray,
        *,
        bit_packed_shots: bool = False,
        bit_packed_predictions: bool = False,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        shots : np.ndarray
            A binary numpy array of dtype `np.uint8` or `bool` with shape `(num_shots, num_detectors)`, where
            here `num_shots` is the number of shots and `num_detectors` is the number of detectors in the `stim.Circuit` or `stim.DetectorErrorModel`.

        Returns
        -------
        np.ndarray
            A 2D numpy array `predictions` of dtype bool, where `predictions[i, :]` is the output of
            `self.decode(shots[i, :])`.
        """

        if bit_packed_shots:
            shots = np.unpackbits(shots, axis=1, bitorder="little")[
                :, : self.num_detectors
            ]

        corrs = self._corr_multiple_rounds_batch(shots)

        predictions = np.zeros(
            (shots.shape[0], self.logical_observables_matrix.shape[0]), dtype=bool
        )
        for i in range(shots.shape[0]):
            predictions[i, :] = (self.logical_observables_matrix @ corrs[i]) % 2

        if bit_packed_predictions:
            predictions = np.packbits(predictions, axis=1, bitorder="little")

        return predictions

    def _corr_multiple_rounds_batch(self, shots: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        shots : np.ndarray
            A binary numpy array of dtype `np.uint8` or `bool` with shape `(num_shots, num_detectors)`, where
            here `num_shots` is the number of shots and `num_detectors` is the number of detectors in the `stim.Circuit` or `stim.DetectorErrorModel`.

        Returns
        -------
        np.ndarray
            A 2D numpy array `corrs` of dtype `np.uint8`, where `corrs[i, :]` is the output of
            `self._corr_multiple_rounds(shots[i, :])`.
        """

        total_corr = np.zeros((shots.shape[0], self.dcm.shape[1]), dtype=np.uint8)
        weights = self._get_weights()
        num_shots = shots.shape[0]

        for decoding in range(self.decodings):
            commit_inds, dec_inds, synd_commit_inds, synd_dec_inds = current_round_inds(
                dcm=self.dcm,
                decoding=decoding,
                window=self.window,
                commit=self.commit,
                num_checks=self.num_checks,
            )

            round_dcm = self.dcm[synd_dec_inds, :]

            decoder = self._get_decoder(decoding, round_dcm, weights)

            for i in range(num_shots):
                corr = decoder.decode(shots[i][synd_dec_inds])
                if decoding != self.decodings - 1:
                    # determine the partial correction / commit the correction
                    total_corr[i][commit_inds] += corr[commit_inds]
                    # modify syndrome to reflect the correction
                    shots[i][synd_dec_inds] ^= round_dcm @ total_corr[i] % 2

                else:
                    # This is the final decoding, commit all
                    total_corr[i][dec_inds] += corr[dec_inds]

            # once all shots have been decoded for this round, update the weights
            weights[commit_inds] = self._min_weight

        return total_corr

    def _get_weights(self) -> np.ndarray:
        """
        Obtain the decoder weights from the priors.
        """

        # This should be np.log1p(dem_matrices.priors) - np.log(dem_matrices.priors) for matching decoders
        # This should be dem_matrices.priors for BP type decoders.

        raise NotImplementedError("This method must be implemented by the subclass.")

    @property
    def _min_weight(self) -> float:
        """
        The minimum weight for the decoder.
        """

        # This should be 0. for BP type decoders.
        # This should be np.log1p(min_float) - np.log(min_float) for matching type decoders.

        raise NotImplementedError("This method must be implemented by the subclass.")

    def _get_decoder(self, decoding: int, round_dcm: np.ndarray, weights: np.ndarray):
        """
        Returns the decoder for a given round.

        Parameters
        ----------
        decoding : int
            The decoding round.

        round_dcm : np.ndarray
            The detector check matrix for the current round.

        weights : np.ndarray
            The weights for the error channel of the decoder.

        Returns
        -------
        Decoder
            The decoder for the current round.

        """

        # If no decoder has been initialized for `decoding`, initialize it
        if not hasattr(self, "_decoders"):
            self._decoders = {}

        if decoding not in self._decoders:
            self._decoders[decoding] = self._init_decoder(round_dcm, weights)

        return self._decoders[decoding]

    def _init_decoder(self, round_dcm: np.ndarray, weights: np.ndarray):
        """
        Initialize the decoder for a given round.
        """

        raise NotImplementedError("This method must be implemented by the subclass.")

def current_round_inds(
    dcm: csr_matrix,
    decoding: int,
    window: int,
    commit: int,
    num_checks: int,
) -> tuple:
    """
    Get the indices of the current round in the detector syndrome.

    Parameters
    ----------
    dcm : csr_matrix
        The detector check matrix.

    decoding : int
        The current decoding round.

    window : int
        The number of rounds in each decoding block.

    commit : int
        The number of rounds the decoding is committed to.

    num_checks : int
        The number of checks CSS code check matrix.

    """
    # detector indices or dcm.shape[0] indices
    num_checks_decoding = num_checks * window
    num_checks_commit = num_checks * commit
    start = decoding * commit * num_checks
    end_commit = start + num_checks_commit
    end_decoding = start + num_checks_decoding

    try:
        min_index = dcm[slice(start, end_commit), :].nonzero()[1].min()
        max_index_commit = dcm[slice(start, end_commit), :].nonzero()[1].max()
    except ValueError:
        min_index = 0
        max_index_commit = 0
    
    try:
        max_index_decoding = dcm[slice(start, end_decoding), :].nonzero()[1].max()
    except ValueError:
        max_index_decoding = 0
    
        # raise ValueError(f'{start}, {end_commit}, {end_decoding}')
        

    # use slices instead of np.arange
    commit_inds = slice(min_index, max_index_commit + 1)
    decoding_inds = slice(min_index, max_index_decoding + 1)

    # use slices instead of np.arange
    synd_commit_inds = slice(start, end_commit)
    synd_decoding_inds = slice(start, end_decoding)

    return commit_inds, decoding_inds, synd_commit_inds, synd_decoding_inds

class BpOsdOverlappingWindowDecoder(BaseOverlappingWindowDecoder):
    def __init__(self, model: stim.DetectorErrorModel, **kwargs):
        self.decoder_config = DEFAULT_BPOSD_DECODER_ARGS | kwargs.pop(
            "decoder_config", {}
        )

        super().__init__(
            model=model,
            **kwargs,
        )

    def _get_dcm(self):
        """
        Set the detector check matrix for the decoder.

        """
        return self.dem_matrices.check_matrix

    def _get_logical_observables_matrix(self):
        """
        Set the logical observables matrix for the decoder.

        """
        return self.dem_matrices.observables_matrix

    @property
    def _min_weight(self):
        """
        Return the minimum weight of the error channel for the decoder.
        """
        return 0.0

    def _get_weights(self):
        """
        Return the weights for the error channel of the decoder obtained from the detector error model.
        """
        return self.dem_matrices.priors

    def _init_decoder(self, round_dcm: np.ndarray, weights: np.ndarray):
        """
        Initialize the decoder for a given round.
        """
        decoder = BpOsdDecoder(
            round_dcm,
            error_channel=list(weights),
            **self.decoder_config,
        )

        return decoder

class LsdOverlappingWindowDecoder(BaseOverlappingWindowDecoder):
    def __init__(self, model: stim.DetectorErrorModel, **kwargs):
        self.decoder_config = DEFAULT_LSD_DECODER_ARGS | kwargs.pop(
            "decoder_config", {}
        )

        super().__init__(
            model=model,
            **kwargs,
        )

    def _get_dcm(self):
        """
        Set the detector check matrix for the decoder.

        """
        return self.dem_matrices.check_matrix

    def _get_logical_observables_matrix(self):
        """
        Set the logical observables matrix for the decoder.

        """
        return self.dem_matrices.observables_matrix

    @property
    def _min_weight(self):
        """
        Return the minimum weight of the error channel for the decoder.
        """
        return 0.0

    def _get_weights(self):
        """
        Return the weights for the error channel of the decoder obtained from the detector error model.
        """
        return self.dem_matrices.priors

    def _init_decoder(self, round_dcm: np.ndarray, weights: np.ndarray):
        """
        Initialize the decoder for a given round.
        """
        decoder = BpLsdDecoder(
            round_dcm,
            error_channel=list(weights),
            **self.decoder_config,
        )

        return decoder

class SinterCompiledDecoder_OWD_Base(CompiledDecoder):
    """A generic class for sinter simulation of decoding stim circuits using the overlapping window approach using a
    sinter compiled decoder that is instantiated using a DEM.

    Args:decoder: The decoder to be used for decoding. This decoder has to implement the `decode_batch` method.
    """

    def __init__(self, decoder):
        self.decoder = decoder

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: np.ndarray,
    ) -> np.ndarray:
        return self.decoder.decode_batch(
            shots=bit_packed_detection_event_data,
            bit_packed_shots=True,
            bit_packed_predictions=True,
        )

class SinterDecoder_Base_OWD(Decoder):
    def __init__(
        self,
        Decoder_cls,  # should be class compatible with SinterCompiledDecoder_OWD_Base
        **decoder_kwargs,
    ):
        self.Decoder_cls = Decoder_cls
        self.decoder_kwargs = decoder_kwargs

    def compile_decoder_for_dem(
        self, *, dem: stim.DetectorErrorModel
    ) -> CompiledDecoder:
        return SinterCompiledDecoder_OWD_Base(
            self.Decoder_cls(dem, **self.decoder_kwargs)
        )

    def decode_via_files(
        self,
        *,
        num_shots: int,
        num_dets: int,
        num_obs: int,
        dem_path: pathlib.Path,
        dets_b8_in_path: pathlib.Path,
        obs_predictions_b8_out_path: pathlib.Path,
        tmp_dir: pathlib.Path,
    ) -> None:
        """Performs decoding by reading problems from, and writing solutions to, file paths.
        Args:
            num_shots: The number of times the circuit was sampled. The number of problems
                to be solved.
            num_dets: The number of detectors in the circuit. The number of detection event
                bits in each shot.
            num_obs: The number of observables in the circuit. The number of predicted bits
                in each shot.
            dem_path: The file path where the detector error model should be read from,
                e.g. using `stim.DetectorErrorModel.from_file`. The error mechanisms
                specified by the detector error model should be used to configure the
                decoder.
            dets_b8_in_path: The file path that detection event data should be read from.
                Note that the file may be a named pipe instead of a fixed size object.
                The detection events will be in b8 format (see
                https://github.com/quantumlib/Stim/blob/main/doc/result_formats.md ). The
                number of detection events per shot is available via the `num_dets`
                argument or via the detector error model at `dem_path`.
            obs_predictions_b8_out_path: The file path that decoder predictions must be
                written to. The predictions must be written in b8 format (see
                https://github.com/quantumlib/Stim/blob/main/doc/result_formats.md ). The
                number of observables per shot is available via the `num_obs` argument or
                via the detector error model at `dem_path`.
            tmp_dir: Any temporary files generated by the decoder during its operation MUST
                be put into this directory. The reason for this requirement is because
                sinter is allowed to kill the decoding process without warning, without
                giving it time to clean up any temporary objects. All cleanup should be done
                via sinter deleting this directory after killing the decoder.
        """
        dem = stim.DetectorErrorModel.from_file(dem_path)
        decoder = self.Decoder_cls(dem, **self.decoder_kwargs)
        shots = stim.read_shot_data_file(
            path=dets_b8_in_path,
            format="b8",
            num_detectors=dem.num_detectors,
            bit_packed=False,
        )
        predictions = decoder.decode_batch(shots)
        stim.write_shot_data_file(
            data=predictions,
            path=obs_predictions_b8_out_path,
            format="b8",
            num_observables=dem.num_observables,
        )

class SinterDecoder_BPOSD_OWD(SinterDecoder_Base_OWD):
    def __init__(
        self,  # should be class compatible with SinterCompiledDecoder_OWD_Base
        **decoder_kwargs,
    ):
        super().__init__(BpOsdOverlappingWindowDecoder, **decoder_kwargs)

class SinterDecoder_LSD_OWD(SinterDecoder_Base_OWD):
    def __init__(
        self,  # should be class compatible with SinterCompiledDecoder_OWD_Base
        **decoder_kwargs,
    ):
        super().__init__(LsdOverlappingWindowDecoder, **decoder_kwargs)

# decoder = tesseract_decoder.tesseract.TesseractDecoder(
#     config=tesseract_decoder.tesseract.TesseractConfig(
#         **self.decoder_config | {'det_orders': tesseract_decoder.utils.build_det_orders(
#             dem, num_det_orders=20, det_order_bfs=True, seed=2384753),
#         }
#     ),
# )

DEFAULT_TESSERACT_CONFIG = {
    'pqlimit': 200000,
    'det_beam': 5,
    'beam_climbing': True,
    'no_revisit_dets': True,
}

