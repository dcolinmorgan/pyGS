import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd

from bootstrap.utils import NetworkUtils

# The bootstrap fit a forked worker runs. Set in the parent before the fork, so
# closures over the data reach the workers without pickling.
_FORK_FIT = None


def _forked_fit(task: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    return _FORK_FIT(task)

try:
    from config import AnalysisConfig
except ImportError:
    # Fallback if config module not available
    @dataclass
    class AnalysisConfig:  # type: ignore[no-redef]
        total_runs: int = 64
        inner_group_size: int = 8
        support_threshold: float = 0.8
        fdr_threshold: float = 0.05
        epsilon: float = 1e-10


def support_bins(n_inner: int, n_outer: int) -> np.ndarray:
    """NB_FDR bin (0-based) of each support count 0..n_inner.

    GeneSPIDER bins support k/n_inner with edges (0:n_outer)/n_outer. The
    last bin is closed, so support 1 shares it with the bin below.
    """
    k = np.arange(n_inner + 1)
    return np.minimum(k * n_outer // n_inner, n_outer - 1)


@dataclass
class NetworkData:
    """Data class to hold network analysis data.

    Attributes:
        Y: Input data matrix
        names: Node names
        N: Number of nodes
        M: Number of measurements/samples
    """

    Y: np.ndarray
    names: list[str]
    N: int
    M: int


@dataclass
class NetworkResults:
    """Results from network bootstrap analysis.

    Attributes:
        xnet: Final network adjacency matrix
        ssum: Sum of sign support
        min_ab: Minimum absolute values
        sxnet: Sign-specific network
        orig_index: Original index (int or list/array if multiple params)
        accumulated: Accumulated statistics (array or list of arrays)
        binned_freq: Binned frequencies (array or list of arrays)
        fp_rate: False positive rate at crossing (float or list/array)
        support: Support at crossing (float or list/array)
        mean_support: Support averaged over outer runs (run_nestboot only)
        run_histograms: Links per support bin in each outer run, shape
            (outer runs, slices, inner runs + 1, 2) for measured and shuffled
        fdr_curve: Shuffled/measured area ratio for the tail starting at each
            NB_FDR bin, shape (slices, outer runs); the top bin has none
    """

    xnet: np.ndarray
    ssum: np.ndarray
    min_ab: np.ndarray
    sxnet: np.ndarray
    orig_index: int | np.ndarray | list[int]
    accumulated: np.ndarray | list[np.ndarray]
    binned_freq: np.ndarray | list[np.ndarray]
    fp_rate: float | np.ndarray | list[float]
    support: float | np.ndarray | list[float]
    gene_i: list[str] | None = None
    gene_j: list[str] | None = None
    mean_support: np.ndarray | None = None
    run_histograms: np.ndarray | None = None
    fdr_curve: np.ndarray | None = None


class Nestboot:
    """Class for performing Network Bootstrap False Discovery Rate analysis.

    This class implements the NB-FDR algorithm for network inference with
    bootstrap-based confidence estimation.
    """

    def __init__(
        self,
        param: Union[logging.Logger, "NetworkData", AnalysisConfig, dict[str, Any]]
        | None = None,
    ) -> None:
        """Initialize Nestboot analyzer.

        Args:
            param: Optional parameter which can be:
                   - logger instance
                   - NetworkData object
                   - AnalysisConfig object
                   - dict with configuration parameters
                   - None (uses defaults)
        """
        # Initialize configuration
        if isinstance(param, AnalysisConfig):
            self.config = param
            self.logger = logging.getLogger(__name__)
            self.data = None
        elif isinstance(param, dict):
            self.config = AnalysisConfig(**param)
            self.logger = logging.getLogger(__name__)
            self.data = None
        elif isinstance(param, logging.Logger):
            self.config = AnalysisConfig()
            self.logger = param
            self.data = None
        elif isinstance(param, NetworkData):
            self.config = AnalysisConfig()
            self.data = param
            self.logger = logging.getLogger(__name__)
        elif param is None:
            self.config = AnalysisConfig()
            self.logger = logging.getLogger(__name__)
            self.data = None
        else:
            raise TypeError(
                "Invalid type for parameter. Expected AnalysisConfig, dict, logging.Logger, or NetworkData."
            )

        self._setup_logging()

    def _setup_logging(self) -> None:
        """Configure logging if no logger was provided."""
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

    def compute_assign_frac(
        self, df: pd.DataFrame, total_runs: int = 64, inner_group_size: int = 8
    ) -> pd.DataFrame:
        """Compute assignment fractions and signs for network links.

        Args:
            df: DataFrame with columns: gene_i, gene_j, run, link_value, param_idx
            total_runs: Number of bootstrap runs
            inner_group_size: Size of groups for sign computation

        Returns:
            DataFrame with computed metrics
        """
        self.logger.debug("Computing assignment fractions")

        # Extract run numbers and filter out runs greater than or equal to total_runs
        df = df[df["run"].astype(int) < total_runs]

        # Check if param_idx exists, otherwise add it (for backward compatibility)
        if "param_idx" not in df.columns:
            df["param_idx"] = 0

        # Group by param_idx and gene pairs
        grouped = df.groupby(["param_idx", "gene_i", "gene_j"], as_index=False)
        run_counts = grouped.agg(
            {
                "run": "nunique",
                "link_value": "sum",  # Sum of weights (we will divide by total_runs for average)
            }
        )
        run_counts["Afrac"] = run_counts["run"] / total_runs
        # Average weight = Sum of weights / Total Runs (treating absent as 0)
        # This gives a "Bagging" style estimator
        run_counts["Aavg"] = run_counts["link_value"] / total_runs

        # Use drop to remove the temporary 'run' count and 'link_value' sum column if not needed
        # We keep Aavg
        results = run_counts.drop(columns=["run", "link_value"])

        # Compute sign fractions for all links
        # We calculate the fraction of *present* runs where the link is positive.
        # This replaces the complex pivot/group logic which only worked for full support.

        self.logger.debug("Computing sign consistency")

        # Create a view/copy to avoid SettingWithCopy warning on original df
        sign_df = df[["param_idx", "gene_i", "gene_j", "link_value"]].copy()
        sign_df["is_pos"] = (sign_df["link_value"] > 0).astype(float)

        sign_stats = sign_df.groupby(["param_idx", "gene_i", "gene_j"])["is_pos"].mean()
        sign_stats.name = "Asign_frac"

        results = results.merge(
            sign_stats, on=["param_idx", "gene_i", "gene_j"], how="left"
        )
        results["Asign_frac"] = results["Asign_frac"].fillna(
            0.5
        )  # Default to ambiguous if missing (shouldn't happen)

        return results

    def nb_fdr(
        self,
        normal_df: pd.DataFrame,
        shuffled_df: pd.DataFrame,
        init: int,
        data_dir: Path,
        fdr: float,
        boot: int,
        node_names: list[str] | None = None,
    ) -> NetworkResults:
        """Perform Network Bootstrap FDR analysis.

        Args:
            normal_df: Normal network data with gene_i, gene_j, run, link_value columns
            shuffled_df: Shuffled network data with same columns
            init: Number of initialization iterations
            data_dir: Directory for output files
            fdr: False Discovery Rate threshold
            boot: Number of bootstrap iterations
            node_names: List of node names to reconstruct the network matrix

        Returns:
            NetworkResults object containing analysis results
        """
        self.logger.info("Starting NB-FDR analysis")

        # Compute assignment fractions
        agg_normal = self.compute_assign_frac(normal_df, init, boot)
        agg_shuffled = self.compute_assign_frac(shuffled_df, init, boot)

        # Rename columns for merging
        for df, suffix in [(agg_normal, "_norm"), (agg_shuffled, "_shuf")]:
            df.rename(
                columns={
                    "Afrac": f"Afrac{suffix}",
                    "Asign_frac": f"Asign_frac{suffix}",
                    "Aavg": f"Aavg{suffix}",
                },
                inplace=True,
            )

        # Merge and compute metrics
        # Merging on param_idx too
        merged = pd.merge(
            agg_normal, agg_shuffled, on=["param_idx", "gene_i", "gene_j"], how="outer"
        ).fillna(0)

        # Pass FDR threshold to compute logic for dynamic thresholding
        results = self._compute_network_metrics(merged, fdr, node_names)

        self.logger.info("NB-FDR analysis completed successfully")
        return results

    def _compute_network_metrics(
        self,
        merged: pd.DataFrame,
        target_fdr: float,
        node_names: list[str] | None = None,
    ) -> NetworkResults:
        """Compute network comparison metrics.

        Args:
            merged: Merged normal and shuffled network data
            target_fdr: Target False Discovery Rate (replacing fixed support_threshold)
            node_names: List of node names for matrix reconstruction

        Returns:
            NetworkResults object
        """
        # Determine unique parameters
        if "param_idx" in merged.columns:
            unique_params = sorted(merged["param_idx"].unique())
        else:
            unique_params = [0]
            merged["param_idx"] = 0

        n_params = len(unique_params)

        # Prepare lists to collect results per parameter
        xnet_list = []
        ssum_list = []
        min_ab_list = []
        sxnet_list = []
        accumulated_list = []
        binned_freq_list = []
        fp_rate_list = []
        support_list = []
        orig_index_list = []

        # We should iterate over range(max(unique_params) + 1) to be safe and fill with empty if missing
        if unique_params:
            try:
                max_param = int(max(unique_params))
                full_param_range: range | list[int] = range(max_param + 1)
            except ValueError:
                full_param_range = [0]
        else:
            full_param_range = [0]

        for p in full_param_range:
            # Filter for current parameter
            sub_merged = merged[merged["param_idx"] == p].copy()

            # --- Dynamic FDR Threshold Calculation ---
            if sub_merged.empty:
                best_t = np.nan  # No links at this sparsity
            else:
                # Equation 1 of Morgan et al. 2019: the cutoff is the smallest
                # support t at which
                #   #{shuffled links with Afrac >= t} / #{normal links with Afrac >= t}
                # is at most target_fdr. Scanning down from 1.0 instead stops at
                # the highest support any normal link reaches, where no shuffled
                # link exists, and keeps only a handful of links.
                t_vals = np.linspace(0.01, 1.0, 100)

                n_norm_arr = sub_merged["Afrac_norm"].values
                n_shuf_arr = sub_merged["Afrac_shuf"].values

                # No t controls FDR: empty network. A dense sparsity has every
                # link at support 1.0 in measured and shuffled runs alike.
                best_t = np.nan

                for t in t_vals:
                    n_norm = (n_norm_arr >= t).sum()
                    if n_norm == 0:
                        break
                    n_shuf = (n_shuf_arr >= t).sum()
                    if n_shuf / n_norm <= target_fdr:
                        best_t = t
                        break

            support_threshold = best_t

            if sub_merged.empty:
                # Handle empty case (no links found for this parameter)
                if node_names:
                    N = len(node_names)
                    xnet = np.zeros((N, N))
                    ssum = np.zeros((N, N))
                    min_ab = np.zeros((N, N))
                    sxnet = np.zeros((N, N))
                else:
                    xnet = np.array([[0]])
                    ssum = np.array([[0]])
                    min_ab = np.array([[0]])
                    sxnet = np.array([[0]])

                accumulated = np.zeros((1, 2))
                binned_freq = np.zeros(10)
            else:
                # Compute metrics vectors
                xnet_vec = (sub_merged["Afrac_norm"] >= support_threshold).astype(float)

                # Sign determination: Map [0,1] back to {-1, +1}
                # Asign_frac_norm is freq of positive signs.
                # >0.5 is (+), <0.5 is (-).
                # Handle exact 0.5 (ambiguous) -> 1 or 0?
                # Let's align with existing dominance.
                signs = np.sign(sub_merged["Asign_frac_norm"] - 0.5)
                signs[signs == 0] = 1  # Force non-zero

                ssum_vec = signs
                min_ab_vec = sub_merged["Afrac_norm"]

                # sxnet: Continuous Ranking Score
                # Use Frequency (Afrac) * Sign.
                # This provides [-1, 1] ranking.
                sxnet_vec = min_ab_vec * ssum_vec

                # Reconstruct matrices if node_names provided
                if node_names:
                    N = len(node_names)
                    xnet = np.zeros((N, N))
                    ssum = np.zeros((N, N))
                    min_ab = np.zeros((N, N))
                    sxnet = np.zeros((N, N))

                    # Map names to indices
                    name_to_idx = {name: i for i, name in enumerate(node_names)}

                    rows = sub_merged["gene_i"].map(name_to_idx)
                    cols = sub_merged["gene_j"].map(name_to_idx)

                    # Drop unmapped
                    valid = rows.notna() & cols.notna()
                    if not valid.all():
                        self.logger.warning(
                            "Some genes in results not found in node_names"
                        )

                    r = rows[valid].astype(int).values
                    c = cols[valid].astype(int).values

                    # Update vectors to match valid
                    valid_xnet = xnet_vec[valid].values
                    valid_ssum = ssum_vec[valid].values
                    valid_min_ab = min_ab_vec[valid].values
                    valid_sxnet = sxnet_vec[valid].values

                    xnet[r, c] = valid_xnet
                    ssum[r, c] = valid_ssum
                    min_ab[r, c] = valid_min_ab
                    sxnet[r, c] = valid_sxnet
                else:
                    xnet = xnet_vec.values
                    ssum = ssum_vec.values
                    min_ab = min_ab_vec.values
                    sxnet = sxnet_vec.values

            xnet_list.append(xnet)
            ssum_list.append(ssum)
            min_ab_list.append(min_ab)
            sxnet_list.append(sxnet)

            # Additional metrics
            accumulated = self._compute_accumulated_stats(sub_merged)
            binned_freq = self._compute_binned_frequencies(sub_merged)

            accumulated_list.append(accumulated)
            binned_freq_list.append(binned_freq)
            fp_rate_list.append(0.0)  # Placeholder/Depr
            support_list.append(support_threshold)
            orig_index_list.append(
                -1 if np.isnan(support_threshold) else int(round(support_threshold * 100))
            )

        # Stack results
        if n_params == 1:
            return NetworkResults(
                xnet=xnet_list[0],
                ssum=ssum_list[0],
                min_ab=min_ab_list[0],
                sxnet=sxnet_list[0],
                orig_index=orig_index_list[0],
                accumulated=accumulated_list[0],
                binned_freq=binned_freq_list[0],
                fp_rate=fp_rate_list[0],
                support=support_list[0],
                gene_i=merged["gene_i"].tolist(),
                gene_j=merged["gene_j"].tolist(),
            )
        else:
            # Stack arrays along 3rd dimension: (N, N, n_params)
            # Assuming xnet_list contains (N, N) arrays
            if node_names:
                xnet_stack = np.stack(xnet_list, axis=2)
                ssum_stack = np.stack(ssum_list, axis=2)
                min_ab_stack = np.stack(min_ab_list, axis=2)
                sxnet_stack = np.stack(sxnet_list, axis=2)
            else:
                # If not using node names, we can't easily stack if shapes differ
                # But typically they would share same gene set from merged
                # For now, let's assume node_names is always provided via run_nestboot
                # or return list of arrays?
                # Stacking 1D arrays -> (L, n_params) ? No, lengths might differ.
                # Just return lists if no node_names?
                # But run_nestboot ensures node_names is mostly present.
                xnet_stack = xnet_list  # type: ignore[assignment]
                ssum_stack = ssum_list  # type: ignore[assignment]
                min_ab_stack = min_ab_list  # type: ignore[assignment]
                sxnet_stack = sxnet_list  # type: ignore[assignment]

            return NetworkResults(
                xnet=xnet_stack,
                ssum=ssum_stack,
                min_ab=min_ab_stack,
                sxnet=sxnet_stack,
                orig_index=orig_index_list,
                accumulated=accumulated_list,
                binned_freq=binned_freq_list,
                fp_rate=fp_rate_list,
                support=support_list,
                gene_i=merged["gene_i"].tolist(),
                gene_j=merged["gene_j"].tolist(),
            )

    def _accumulate(
        self,
        boo_alink: list[np.ndarray],
        boo_shuffle_alink: list[np.ndarray],
        init: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Accumulate network statistics from bootstrap samples.

        Args:
            boo_alink: Bootstrap network samples
            boo_shuffle_alink: Shuffled bootstrap samples
            init: Number of iterations

        Returns:
            Tuple containing:
            - accumulated: Accumulated statistics
            - sup_over: Support overlap
            - shu_over: Shuffle overlap
            - overlaps_support: Support overlaps
            - overlaps_shuffle: Shuffle overlaps
            - freq: Frequency statistics
        """
        self.logger.debug("Accumulating network statistics")

        estimated_support_net: list[np.ndarray] = []
        estimated_shuffle_net: list[np.ndarray] = []
        overlaps_support: list[np.ndarray] = []
        overlaps_shuffle: list[np.ndarray] = []

        for i in range(len(boo_alink)):
            est_net, ovr_sup = self._structure_boot(
                boo_alink, i, estimated_support_net, init
            )
            est_shuf, ovr_shuf = self._structure_boot(
                boo_shuffle_alink, i, estimated_shuffle_net, init
            )

            estimated_support_net.extend(est_net)
            overlaps_support.extend(ovr_sup)
            estimated_shuffle_net.extend(est_shuf)
            overlaps_shuffle.extend(ovr_shuf)

        freq = np.concatenate([estimated_support_net, estimated_shuffle_net])

        sup_over = np.zeros(init + 1)
        shu_over = np.zeros(init + 1)

        for k in range(init):
            sup_over[k] = self._structure_support(overlaps_support, k, init)
            shu_over[k] = self._structure_support(overlaps_shuffle, k, init)

        # Replace NaN values with 0
        sup_over = np.nan_to_num(sup_over)
        shu_over = np.nan_to_num(shu_over)

        accumulated = np.column_stack([sup_over, shu_over])

        return (
            accumulated,
            sup_over,
            shu_over,
            np.array(overlaps_support),
            np.array(overlaps_shuffle),
            freq,
        )

    def _structure_boot(
        self,
        boot_links: list[np.ndarray],
        idx: int,
        estimated_net: list[np.ndarray],
        init: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Process bootstrap samples for network structure.

        Args:
            boot_links: List of bootstrap network samples
            idx: Current index
            estimated_net: List to store estimated network values
            init: Number of iterations

        Returns:
            Tuple containing estimated network values and overlaps
        """
        tmp = boot_links[idx]
        estimated_net.append(tmp.flatten())
        overlaps = [tmp.flatten()]
        return estimated_net, overlaps

    def _structure_support(
        self, overlaps: list[np.ndarray], k: int, init: int
    ) -> float:
        """Calculate structure support statistics.

        Args:
            overlaps: List of overlap matrices
            k: Current iteration index
            init: Number of iterations

        Returns:
            Support statistic value
        """
        threshold = k / init
        overlaps_array = np.array(overlaps)
        intersect = np.sum(NetworkUtils.matrix_and(overlaps_array >= threshold))
        union = np.sum(NetworkUtils.matrix_or(overlaps_array >= threshold))
        return intersect / union if union != 0 else 0.0

    def _find_fdr_cutoff(
        self, binned_freq: np.ndarray, accumulated: np.ndarray, fdr: float
    ) -> int:
        """Find the index where FDR threshold is crossed.

        Args:
            binned_freq: Binned frequency data
            accumulated: Accumulated statistics
            fdr: False discovery rate threshold

        Returns:
            Index where FDR threshold is crossed
        """
        # Simple implementation: find first index where FP rate <= FDR
        for i in range(len(binned_freq)):
            if i < len(accumulated):
                fp_rate = (
                    accumulated[i, 1] / accumulated[i, 0]
                    if accumulated[i, 0] > 0
                    else 0.0
                )
                if fp_rate <= fdr:
                    return i
        return len(binned_freq) - 1  # Return last index if no cutoff found

    def _get_plottable_results(
        self,
        freq: np.ndarray,
        init: int,
        accumulated: np.ndarray,
        overlaps_support: np.ndarray,
        fdr: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
        """Generate plottable results from analysis.

        Args:
            freq: Frequency statistics
            init: Number of iterations
            accumulated: Accumulated statistics
            overlaps_support: Support overlaps
            fdr: False Discovery Rate threshold

        Returns:
            Tuple containing plot-ready results
        """
        binned_freq = NetworkUtils.calc_bin_freq(freq, init)[0]
        y_range = np.array([0, 1])  # Placeholder for actual y-range calculation

        orig_index = self._find_fdr_cutoff(binned_freq, accumulated, fdr)

        support_threshold = (orig_index - 1) / init
        final_net = NetworkUtils.matrix_and(overlaps_support >= support_threshold)

        overlap_100 = accumulated[-1, :]
        overlap_cross = accumulated[orig_index, :]
        support_cross = support_threshold

        tmp_sum = np.sum(binned_freq[orig_index:], axis=0)
        fp_rate_cross = tmp_sum[1] / tmp_sum[0] if tmp_sum[0] != 0 else 0.0

        return (
            y_range,
            overlap_100,
            final_net,
            overlap_cross,
            support_cross,
            fp_rate_cross,
            orig_index,
        )

    def _compute_accumulated_stats(self, merged: pd.DataFrame) -> np.ndarray:
        """Compute accumulated statistics from merged results.

        This implementation computes cumulative sums of 'Afrac_norm' and 'Afrac_shuf'
        in the merged DataFrame after sorting by 'Afrac_norm'.

        Args:
            merged: Merged DataFrame containing 'Afrac_norm' and 'Afrac_shuf' columns.

        Returns:
            A 2D numpy array containing the accumulated stats.
        """
        sorted_df = merged.sort_values("Afrac_norm")
        cum_sum_norm = sorted_df["Afrac_norm"].cumsum().to_numpy()
        cum_sum_shuf = sorted_df["Afrac_shuf"].cumsum().to_numpy()
        return np.column_stack((cum_sum_norm, cum_sum_shuf))

    def _compute_binned_frequencies(
        self, merged: pd.DataFrame, bins: int = 10
    ) -> np.ndarray:
        """Compute binned frequencies for the 'Afrac_norm' values.

        Args:
            merged: Merged DataFrame from which to compute the histogram.
            bins: Number of bins to use.

        Returns:
            A normalized frequency histogram as a numpy array.
        """
        hist, _ = np.histogram(merged["Afrac_norm"], bins=bins, range=(0, 1))
        if hist.sum() > 0:
            result: np.ndarray = hist.astype(float) / hist.sum()
            return result
        result2: np.ndarray = hist.astype(float)
        return result2

    def export_results(self, results: NetworkResults, txt_file: Path) -> None:
        """Export analysis results to a text file.

        Args:
            results: NetworkResults object
            txt_file: Path to the text file to be written
        """
        def _fmt_metric(value: object) -> str:
            if isinstance(value, (list, tuple, np.ndarray)):
                vals = np.atleast_1d(np.asarray(value, dtype=object)).ravel()
                parts = []
                for v in vals:
                    try:
                        parts.append(f"{float(v):.3f}")
                    except (TypeError, ValueError):
                        parts.append(str(v))
                return "[" + ", ".join(parts) + "]"
            return f"{float(value):.3f}"

        def _write_array(handle, value: object) -> None:
            try:
                arr = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                handle.write(f"{value}\n")
                return
            if arr.ndim == 0:
                handle.write(f"{float(arr):.4f}\n")
            elif arr.size == 0:
                handle.write("\n")
            else:
                np.savetxt(handle, arr if arr.ndim > 1 else arr[np.newaxis, :], fmt="%.4f")

        with open(txt_file, "w") as f:
            f.write("Network Bootstrap FDR Analysis Results\n")
            f.write("=" * 40 + "\n")
            f.write(f"Orig Index: {results.orig_index}\n")
            f.write(f"FP Rate: {_fmt_metric(results.fp_rate)}\n")
            f.write(f"Support Threshold: {_fmt_metric(results.support)}\n")
            f.write(f"xnet shape: {results.xnet.shape}\n")
            f.write(f"ssum shape: {results.ssum.shape}\n")
            f.write(f"min_ab shape: {results.min_ab.shape}\n")
            f.write(f"sxnet shape: {results.sxnet.shape}\n")
            # One array per sparsity slice when the inference returns several.
            acc = results.accumulated
            acc_blocks = acc if isinstance(acc, list) else [acc]
            freq = results.binned_freq
            freq_blocks = freq if isinstance(freq, list) else [freq]
            f.write("Accumulated (first 5 rows):\n")
            for k, block in enumerate(acc_blocks):
                if len(acc_blocks) > 1:
                    f.write(f"[slice {k}]\n")
                _write_array(f, [] if block is None else np.asarray(block)[:5])
            f.write("\nBinned frequencies:\n")
            for k, block in enumerate(freq_blocks):
                if len(freq_blocks) > 1:
                    f.write(f"[slice {k}] ")
                # One row each for measured and shuffled.
                arr = np.asarray(block)
                _write_array(f, arr.T if arr.ndim == 2 else arr)

    def plot_analysis_results(
        self, merged: pd.DataFrame, plot_file: Path, bins: int = 10
    ) -> None:
        """Plot analysis results with link frequencies for normal and shuffled data.

        Args:
            merged: Merged DataFrame with 'Afrac_norm' and 'Afrac_shuf' columns.
            plot_file: Path to save the plot image.
            bins: Number of bins for support.
        """
        # Bin data
        support_bins = np.linspace(0, 1, bins + 1)
        bin_centers = (support_bins[:-1] + support_bins[1:]) / 2
        counts_norm, _ = np.histogram(merged["Afrac_norm"], bins=support_bins)
        counts_shuf, _ = np.histogram(merged["Afrac_shuf"], bins=support_bins)
        freq_norm = (
            counts_norm.astype(float) / counts_norm.sum()
            if counts_norm.sum() > 0
            else counts_norm.astype(float)
        )
        freq_shuf = (
            counts_shuf.astype(float) / counts_shuf.sum()
            if counts_shuf.sum() > 0
            else counts_shuf.astype(float)
        )

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))

        # Line plots with distinct styles
        ax.plot(
            bin_centers,
            freq_norm,
            color="#1b9e77",
            marker="o",
            linestyle="-",
            linewidth=2,
            label="Normal Data",
        )
        ax.plot(
            bin_centers,
            freq_shuf,
            color="#d95f02",
            marker="^",
            linestyle="--",
            linewidth=2,
            label="Shuffled Data",
        )

        # Aesthetics and readability
        ax.set_xlabel("Support", fontsize=12)
        ax.set_ylabel("Link Frequency", fontsize=12)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.3)  # Light grid

        # Highlight max difference
        diff = freq_norm - freq_shuf
        max_diff_idx = np.argmax(np.abs(diff))
        ax.annotate(
            f"Max Diff: {diff[max_diff_idx]:.2f}",
            xy=(
                bin_centers[max_diff_idx],
                max(freq_norm[max_diff_idx], freq_shuf[max_diff_idx]),
            ),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            arrowprops=dict(arrowstyle="->", color="gray"),
        )

        # Legend with title
        ax.legend(title="Data Type", loc="upper right", fontsize=10, title_fontsize=12)

        # Optional: Add support threshold (e.g., 0.8 from your code)
        ax.axvline(
            x=0.8, color="gray", linestyle="--", alpha=0.5, label="Threshold (0.8)"
        )
        # if 'Threshold (0.8)' not in [l.get_label() for l in ax.get_legend_handlers_labels()[1]]:
        # ax.legend(title='Data Type', loc='upper right', fontsize=10, title_fontsize=12)

        fig.tight_layout()
        plt.savefig(plot_file, dpi=300, bbox_inches="tight")  # Ensure annotations fit
        plt.close()

    def compute_network_density(
        self, df: pd.DataFrame, threshold: float = 0.0
    ) -> pd.DataFrame:
        """Compute network density per run.

        Network density is calculated as the number of links (edges) between gene_i and gene_j
        divided by the total number of possible edges among unique genes, per run.
        A link is counted if its absolute link_value exceeds the threshold.

        Args:
            df: DataFrame with columns 'gene_i', 'gene_j', 'link_value', 'run'.
            threshold: Minimum absolute link_value to consider a link present (default 0.0).

        Returns:
            DataFrame with columns 'run', 'num_links', 'num_nodes', 'density_simple', 'density'.
        """
        self.logger.debug("Computing network density per run")

        # Filter links by threshold and ensure unique links per run
        df_filtered = df[df["link_value"].abs() > threshold].drop_duplicates(
            subset=["gene_i", "gene_j", "run"]
        )

        # Group by run
        grouped = df_filtered.groupby("run")

        # Compute metrics per run
        results = []
        for run, group in grouped:
            # Number of links (unique edges)
            num_links = len(group)

            # Unique nodes (union of gene_i and gene_j)
            nodes = set(group["gene_i"]).union(group["gene_j"])
            num_nodes = len(nodes)

            # Simple density: links / nodes
            density_simple = num_links / num_nodes if num_nodes > 0 else 0.0

            # Standard density: links / possible edges (directed graph)
            # Possible edges = N * (N - 1) for directed graphs
            possible_edges = num_nodes * (num_nodes - 1) if num_nodes > 1 else 1
            density = num_links / possible_edges if possible_edges > 0 else 0.0

            results.append(
                {
                    "run": run,
                    "num_links": num_links,
                    "num_nodes": num_nodes,
                    "density_simple": density_simple,
                    "density": density,
                }
            )

        # Convert to DataFrame
        result_df = pd.DataFrame(results)
        self.logger.info(f"Computed network density for {len(result_df)} runs")
        return result_df

    def run_nestboot(
        self,
        dataset: Any,
        inference_method: Any,
        nest_runs: int = 50,
        boot_runs: int = 50,
        seed: int = 42,
        method_kwargs: dict[str, Any] | None = None,
        method_params: dict[str, Any] | None = None,
        keep_design: bool = False,
        processes: int = 0,
    ) -> NetworkResults:
        """Run NestBoot (Morgan et al. 2019) as in GeneSPIDER's Methods.NestBoot.

        Each of the nest_runs outer runs fits boot_runs bootstraps of the
        measured data and boot_runs bootstraps of one shuffled copy, in which
        each sample's values are permuted across genes. A link's support in an
        outer run is the fraction of that run's boot_runs fits containing it.

        Support from all outer runs is pooled into nest_runs bins with edges
        (0:nest_runs)/nest_runs, as in GeneSPIDER's NB_FDR. Each tail of bins
        whose shuffled trapezoid area is at most fdr times the measured area
        moves the cutoff down one bin (FDRcutoff). The binary network keeps
        links whose support clears the cutoff in every outer run.
        mean_support is the support averaged over outer runs, for a network
        without that intersection.

        A plain bootstrap is redrawn until P keeps full rank, as in GeneSPIDER.
        With keep_design, each bootstrap resamples samples within groups that
        share the same perturbation (column of P), so every perturbation stays
        in every draw. The full-rank redraw never succeeds on a design with 2
        replicates per knockdown.

        Args:
            dataset: Data object containing the dataset
            inference_method: Inference method - can be:
                - A callable function that takes (dataset, **kwargs)
                - An inference method class (like Lasso) that will be called with method_params
            nest_runs: Number of outer runs
            boot_runs: Number of inner runs
            seed: Random seed
            method_kwargs: Additional arguments for callable inference_method
            method_params: Parameters to pass to inference method class (e.g., {'alpha_range': zetavec})
            keep_design: Bootstrap within replicate groups of P
            processes: Fit bootstraps in this many forked processes instead of
                threads, for methods that hold the GIL. 0 uses threads

        Returns:
            NetworkResults object
        """
        from analyze.Data import Data

        if method_kwargs is None:
            method_kwargs = {}
        if method_params is None:
            method_params = {}

        np.random.seed(seed)

        # Access underlying Dataset object
        if hasattr(dataset, "Y") and dataset.Y is not None:
            ds_obj = dataset
        elif hasattr(dataset, "data") and dataset.data is not None:
            ds_obj = dataset.data
        else:
            ds_obj = dataset

        n_genes = ds_obj.N
        n_samples = ds_obj.M

        # Keep clean copies of the original data for bootstrapping
        original_Y = ds_obj.Y.copy()
        original_P = ds_obj.P.copy()

        n_outer, n_inner = nest_runs, boot_runs
        if keep_design:
            _, design_group = np.unique(
                np.asarray(original_P).T, axis=0, return_inverse=True
            )
            groups = [
                np.flatnonzero(design_group.ravel() == g)
                for g in range(int(design_group.max()) + 1)
            ]

            def _draw() -> np.ndarray:
                return np.concatenate(
                    [np.random.choice(g, size=len(g), replace=True) for g in groups]
                )

        else:
            full_rank = min(original_P.shape)
            check_rank = bool(np.linalg.matrix_rank(original_P) >= full_rank)
            rank_failures = 0

            def _draw() -> np.ndarray:
                # GeneSPIDER redraws without limit; stop checking once 100
                # draws in a row lose rank, since P is then rarely recoverable.
                nonlocal check_rank, rank_failures
                idx = np.random.choice(n_samples, size=n_samples, replace=True)
                tries = 1
                while (
                    check_rank
                    and np.linalg.matrix_rank(original_P[:, idx]) < full_rank
                ):
                    if tries == 100:
                        rank_failures += 1
                        check_rank = False
                        break
                    idx = np.random.choice(n_samples, size=n_samples, replace=True)
                    tries += 1
                return idx

        # Draw order per outer run: measured bootstraps, shuffle, shuffled bootstraps.
        boot_indices = []
        shuffled_Y = []
        shuffled_indices = []
        for _ in range(n_outer):
            boot_indices.append([_draw() for _ in range(n_inner)])
            gene_order = np.argsort(np.random.rand(n_genes, n_samples), axis=0)
            shuffled_Y.append(np.take_along_axis(original_Y, gene_order, axis=0))
            shuffled_indices.append([_draw() for _ in range(n_inner)])
        if not keep_design and rank_failures:
            self.logger.warning(
                "Bootstraps of P lost full rank 100 times in a row; "
                "using plain bootstrap draws from then on"
            )

        from threadpoolctl import threadpool_limits

        from datastruct.Dataset import Dataset

        def _call(data_obj: Data) -> np.ndarray:
            if callable(inference_method) and method_params:
                result = inference_method(data_obj, **method_params)
            else:
                result = inference_method(data_obj, **method_kwargs)
            if isinstance(result, tuple):
                result = result[0]
            return np.asarray(result, dtype=float)

        def _wrap(Y: np.ndarray, P: np.ndarray) -> Data:
            obj = Dataset()
            obj._Y = Y
            obj._P = P
            obj._network = getattr(ds_obj, "_network", None)
            obj._names = getattr(ds_obj, "_names", None)
            obj._E = getattr(ds_obj, "_E", None)
            obj._lambda = getattr(ds_obj, "_lambda", None)
            obj._dataset_name = getattr(ds_obj, "_dataset_name", "Bootstrap")
            return Data(obj)

        def _fit(task: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
            r, side, q = task
            Y = original_Y if side == 0 else shuffled_Y[r]
            idx = (boot_indices if side == 0 else shuffled_indices)[r][q]
            with threadpool_limits(limits=1):
                arr = _call(_wrap(Y[:, idx].copy(), original_P[:, idx].copy()))
            if arr.ndim == 2:
                arr = arr[:, :, None]
            present = np.abs(arr) > 1e-6
            diag = np.arange(arr.shape[0])
            present[diag, diag, :] = False
            return present, (arr > 0) & present

        # side 0 is measured, side 1 shuffled.
        tasks = [
            (r, side, q)
            for r in range(n_outer)
            for side in (0, 1)
            for q in range(n_inner)
        ]
        total_fits = len(tasks)

        # The first fit runs alone to size the accumulators and fail fast.
        first = _fit(tasks[0])
        shape = first[0].shape
        n_slices = shape[2]
        offdiag = ~np.eye(n_genes, dtype=bool)
        count_dtype = np.uint16 if n_inner < 2**16 else np.uint32
        run_hist = np.zeros((n_outer, n_slices, n_inner + 1, 2), dtype=np.int64)
        lo = np.full((2,) + shape, n_inner, dtype=count_dtype)
        hi = np.zeros((2,) + shape, dtype=count_dtype)
        total = np.zeros(shape, dtype=np.int64)
        positive = np.zeros(shape, dtype=np.int64)
        in_flight: dict[int, np.ndarray] = {}
        fits_done = np.zeros(n_outer, dtype=int)

        def _finish(r: int) -> None:
            counts = in_flight.pop(r)
            for side in (0, 1):
                for p in range(n_slices):
                    run_hist[r, p, :, side] = np.bincount(
                        counts[side][:, :, p][offdiag], minlength=n_inner + 1
                    )
            np.minimum(lo, counts, out=lo)
            np.maximum(hi, counts, out=hi)
            np.add(total, counts[0], out=total)

        def _record(
            task: tuple[int, int, int], result: tuple[np.ndarray, np.ndarray] | None
        ) -> None:
            r, side, _ = task
            counts = in_flight.setdefault(r, np.zeros((2,) + shape, dtype=count_dtype))
            if result is not None:
                present, pos = result
                if present.shape != shape:
                    raise ValueError(f"Inference shape {present.shape} != {shape}")
                counts[side] += present
                if side == 0:
                    np.add(positive, pos, out=positive)
            fits_done[r] += 1
            if fits_done[r] == 2 * n_inner:
                _finish(r)

        _record(tasks[0], first)
        del first
        done = 1
        failures = 0
        step = max(1, total_fits // 20)
        print(f"  NestBoot {done}/{total_fits}", flush=True)
        if processes:
            global _FORK_FIT
            _FORK_FIT = _fit
            pool = ProcessPoolExecutor(
                max_workers=min(processes, total_fits),
                mp_context=multiprocessing.get_context("fork"),
            )
            fit = _forked_fit
        else:
            pool = ThreadPoolExecutor(max_workers=min(os.cpu_count() or 1, total_fits))
            fit = _fit
        with pool:
            futures = {pool.submit(fit, t): t for t in tasks[1:]}
            for fut in as_completed(list(futures)):
                # Drop the finished future so its matrices can be freed.
                task = futures.pop(fut)
                try:
                    result = fut.result()
                except Exception as exc:
                    failures += 1
                    self.logger.error(f"Bootstrap fit {task} failed: {exc}")
                    result = None
                _record(task, result)
                done += 1
                if done % step == 0 or done == total_fits:
                    print(f"  NestBoot {done}/{total_fits}", flush=True)

        if failures:
            self.logger.warning(
                f"{failures} of {total_fits} bootstrap fits failed "
                "and count as empty networks"
            )
        fdr = self.config.fdr_threshold if hasattr(self, "config") else 0.05
        return self._nested_fdr(run_hist, lo, hi, total, positive, n_outer, n_inner, fdr)

    def _nested_fdr(
        self,
        run_hist: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        total: np.ndarray,
        positive: np.ndarray,
        n_outer: int,
        n_inner: int,
        fdr: float,
        mask: np.ndarray | None = None,
    ) -> NetworkResults:
        """Cutoff and networks from per-outer-run support, as GeneSPIDER's NB_FDR.

        Args:
            run_hist: Links per support count in each outer run, shape
                (outer, slices, inner + 1, 2) for measured and shuffled
            lo: Lowest support count over outer runs, shape (2, N, N, slices)
            hi: Highest support count over outer runs, same shape as lo
            total: Measured presence count over all fits, shape (N, N, slices)
            positive: Measured fits with a positive coefficient, same shape
            n_outer: Number of outer runs
            n_inner: Number of inner bootstraps per outer run
            fdr: False discovery rate threshold
            mask: Links that may be kept, shape of ``total`` without slices.
                Default: every off-diagonal link. Arrays shaped (links, 1,
                slices) with a (links, 1) mask score an edge list

        Returns:
            NetworkResults with xnet the intersection over outer runs at the cutoff
        """
        if n_outer < 2:
            raise ValueError("NestBoot needs at least 2 outer runs")
        n_genes, _, n_slices = total.shape
        n_bins = n_outer
        to_bin = support_bins(n_inner, n_outer)
        offdiag = ~np.eye(n_genes, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        mean_support = total / (n_outer * n_inner)
        sign = np.where(2 * positive >= total, 1.0, -1.0)
        sign[total == 0] = 0.0
        xnet = np.zeros(total.shape)
        fdr_curve = np.full((n_slices, n_bins), np.nan)
        accumulated: list[np.ndarray] = []
        binned_freq: list[np.ndarray] = []
        fp_rate: list[float] = []
        support: list[float] = []
        orig_index: list[int] = []

        for p in range(n_slices):
            counts = np.zeros((n_bins, 2))
            np.add.at(counts, to_bin, run_hist[:, p].sum(axis=0))
            freq = counts / counts.sum(axis=0, keepdims=True)
            # FDRcutoff: trapezoid area under each tail from bin s to the top
            # bin, s = n_bins - 2 down to 0. Both columns total outer runs x
            # links, so areas of counts give the ratio of areas of freq.
            tail = np.cumsum(counts[::-1], axis=0)[::-1]
            area = tail - 0.5 * (counts + counts[-1])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = area[:, 1] / area[:, 0]
            fdr_curve[p, :-1] = ratio[:-1]
            # GeneSPIDER counts the passing tails rather than scanning for the
            # first failure; the two agree while the ratio falls with support.
            # With no passing tail, bin_cutoff is the top bin and cutoff 1.
            n_pass = int(np.sum(ratio[:-1] <= fdr))
            cut_bin = n_bins - n_pass  # 1-based, GeneSPIDER's bin_cutoff
            # GeneSPIDER divides by 100, written for 100 outer runs; this is the
            # upper edge of bin cut_bin, one bin above the start of the tail.
            cutoff = cut_bin / n_outer
            xnet[:, :, p] = (
                lo[0][:, :, p].astype(np.int64) * n_outer >= cut_bin * n_inner
            ) & offdiag
            kept = counts[cut_bin - 1 :].sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                fp = np.nan_to_num(kept[1] / kept[0], nan=0.0, posinf=np.inf)

            # Overlap of outer runs at support k/n_outer: links at or above it
            # in every run over links at or above it in any run.
            overlap = np.zeros((n_outer + 1, 2))
            for side in (0, 1):
                k_lo = lo[side][:, :, p][offdiag].astype(np.int64) * n_outer // n_inner
                k_hi = hi[side][:, :, p][offdiag].astype(np.int64) * n_outer // n_inner
                inter = np.cumsum(np.bincount(k_lo, minlength=n_outer + 1)[::-1])[::-1]
                union = np.cumsum(np.bincount(k_hi, minlength=n_outer + 1)[::-1])[::-1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    overlap[1:, side] = np.where(
                        union[1:] > 0, inter[1:] / union[1:], 0.0
                    )

            accumulated.append(overlap)
            binned_freq.append(freq)
            fp_rate.append(float(fp))
            support.append(float(cutoff))
            orig_index.append(cut_bin)

        min_support = lo[0] / n_inner
        sxnet = sign * mean_support
        if n_slices == 1:
            return NetworkResults(
                xnet=xnet[:, :, 0],
                ssum=sign[:, :, 0],
                min_ab=min_support[:, :, 0],
                sxnet=sxnet[:, :, 0],
                orig_index=orig_index[0],
                accumulated=accumulated[0],
                binned_freq=binned_freq[0],
                fp_rate=fp_rate[0],
                support=support[0],
                mean_support=mean_support[:, :, 0],
                run_histograms=run_hist,
                fdr_curve=fdr_curve,
            )
        return NetworkResults(
            xnet=xnet,
            ssum=sign,
            min_ab=min_support,
            sxnet=sxnet,
            orig_index=orig_index,
            accumulated=accumulated,
            binned_freq=binned_freq,
            fp_rate=fp_rate,
            support=support,
            mean_support=mean_support,
            run_histograms=run_hist,
            fdr_curve=fdr_curve,
        )
