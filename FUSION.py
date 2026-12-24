"""FUSION pruning for the public ALIGNN implementation.

Drop this file into the repository root.  With the new proxy checkpoint:
    python FUSION.py --data-path ./data

The checkpoint owns the train/val/test manifest. Public IDs in splits and
run(indices=...) are CIF IDs. Arrays and masks use structure_ids order
(train followed by val). Rank and prune this pool jointly, then keep each
survivor in its original split. The test set is never scored or pruned.
"""
import argparse
import copy
import csv
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import dgl
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from tqdm import tqdm
import yaml

from models.alignn import ALIGNN, Graph

SPLITS = ("train", "val", "test")
DEFAULT_CHECKPOINT = "surrogate/perovskites/ALIGNN/example.pth.tar"


def ts():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _int_id(value):
    """The public ALIGNN loader consumes numeric CIF IDs, never row offsets."""
    if isinstance(value, (bool, np.bool_)) or not (
        isinstance(value, (int, np.integer)) or
        (isinstance(value, str) and value.strip().isdecimal())
    ):
        raise ValueError(f"Invalid numeric CIF ID: {value!r}")
    value = int(value)
    if value < 0:
        raise ValueError("CIF IDs must be nonnegative")
    return value


def _checked_splits(splits, ids):
    if not isinstance(splits, dict) or any(k not in splits for k in SPLITS):
        raise ValueError("Expected train/val/test CIF IDs in checkpoint['splits']. "
                         "Retrain the surrogate for this partition. Legacy weights are unsafe.")
    result = {}
    seen = set()
    for k in SPLITS:
        if not isinstance(splits[k], (list, tuple, np.ndarray)):
            raise ValueError(f"Expected an ID list for {k}")
        values = [_int_id(i) for i in splits[k]]
        group = set(values)
        if not values or len(group) != len(values) or seen.intersection(group):
            raise ValueError(f"Empty, duplicate or overlapping CIF IDs in {k}")
        seen.update(group)
        result[k] = values
    if seen != set(ids):
        raise ValueError("Split IDs do not cover exactly the dataset's CIF IDs")
    return result


def _random_split(ids, test_size, val_size, random_state):
    if not (0 < test_size < 1 and 0 < val_size < 1 - test_size):
        raise ValueError("test_size and val_size must be positive fractions summing to < 1")
    pool, test = train_test_split(sorted(ids), test_size=test_size, random_state=random_state)
    train, val = train_test_split(pool, test_size=val_size / (1-test_size),
                                  random_state=random_state)
    return dict(train=train, val=val, test=test)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key(*parts):
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_splits_from_json_files(train_file, val_file, test_file, model_key="0"):
    """Read a complete, unpruned reference split using the public JSON layout."""
    result = {}
    for name, path in zip(SPLITS, (train_file, val_file, test_file)):
        with open(path, encoding="utf-8") as f:
            result[name] = json.load(f)[str(model_key)]
    return result


class FUSION:
    def __init__(self, config_path, checkpoint_path, data_path, task, epsilon=0.1,
                 gamma=0.1, Lambda=1, cache_dir="./fusion_cache", *,
                 random_state=None, test_size=None, val_size=None, predefined_splits=None,
                 device=None):
        self.config_path, self.checkpoint_path = str(config_path), str(checkpoint_path)
        self.data_path, self.task = str(data_path), str(task)
        self.epsilon, self.gamma, self.Lambda = float(epsilon), float(gamma), float(Lambda)
        self.cache_dir = Path(cache_dir)
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)["Models"]["ALIGNN"]
        self.config = {"Models": config}
        if str(config.get("evidential")).lower() != "true":
            raise ValueError("ALIGNN must have an evidential regression head")

        # Read the ID column only. CIFs can also be used without a label CSV.
        root = Path(self.data_path) / self.task
        tokens = {}
        table = root / "targets.csv"
        if table.is_file():
            with table.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.reader(f):
                    if not row:
                        continue
                    i = _int_id(row[0])
                    if i in tokens:
                        raise ValueError(f"Duplicate CIF ID {i} in targets.csv")
                    tokens[i] = row[0].strip()
        else:
            for path in root.glob("*.cif"):
                token = path.stem
                i = _int_id(token.removeprefix("JVASP-"))
                if i in tokens:
                    raise ValueError(f"Ambiguous CIF ID {i}")
                tokens[i] = token
        if not tokens:
            raise FileNotFoundError(f"No CIF IDs found in {root}")
        self._ids = sorted(tokens)
        self.checkpoint_sha256 = _sha256(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if self.checkpoint_sha256 != _sha256(checkpoint_path):
            raise RuntimeError("Checkpoint changed during loading. Retry with a stable copy.")
        self.splits = _checked_splits(ckpt.get("splits"), self._ids)
        if ckpt.get("normalizer_fit") != "train":
            raise ValueError("Checkpoint must record normalizer_fit='train'. Retrain the proxy.")
        if ckpt.get("args", {}).get("task", self.task) != self.task:
            raise ValueError("Surrogate checkpoint task mismatch")
        trained = ckpt.get("config", {})
        for key in ("model_setting", "max_neighbors", "cutoff", "cutoff_extra", "use_canonize"):
            if key in trained and trained[key] != config[key]:
                raise ValueError(f"Checkpoint and config differ on {key}")
        self.split_config = ckpt.get("split_config", {})
        self.random_state = self.split_config.get("random_state", ckpt.get("args", {}).get("seed", 0))
        if predefined_splits is not None:
            self._require_same_split(predefined_splits)
        self._check_request(random_state, test_size, val_size)

        # One ranking and one removal budget for the original train + val IDs.
        # Keep the checkpoint manifest intact for restoring split membership.
        self.structure_ids = self.splits["train"] + self.splits["val"]
        self._position = {i: pos for pos, i in enumerate(self.structure_ids)}
        self.structure_paths = []
        content = hashlib.sha256()
        for i in self.structure_ids:
            path = root / (tokens[i] + ".cif")
            if not path.is_file():
                path = root / f"JVASP-{i}.cif"
            if not path.is_file():
                raise FileNotFoundError(f"Missing train/val CIF for ID {i} under {root}")
            self.structure_paths.append(str(path))
            content.update(hashlib.sha256(path.read_bytes()).digest())

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = ALIGNN(evidential="True", **config["model_setting"])
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.soap_params = dict(r_cut=5.0, n_max=8, l_max=6, sigma=0.5,
                                periodic=True, average="off", sparse=False)
        self.symprec = 1e-5
        self.uncertainties = self.soap_features = self.influence_scores = None
        self.targets = None  # No labels enter the pruning pipeline.
        self.pruning_mask = self.distance_matrix = None
        self.value_cache = {}
        self._unc_key = self._soap_key = self._score_key = None
        self._base = _key("fusion-train-val-v4", self.task, self.splits, content.hexdigest(),
                          self.checkpoint_sha256, config)
        self.cache_dir = self.cache_dir / self._base
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.output_dir = None

    def _require_same_split(self, requested):
        candidate = _checked_splits(requested, self._ids)
        if any(set(candidate[k]) != set(self.splits[k]) for k in SPLITS):
            raise ValueError("Split differs from the training manifest. Use the surrogate "
                             "trained for this fold or omit the split arguments.")

    def _check_request(self, random_state, test_size, val_size):
        if random_state is None and test_size is None and val_size is None:
            return
        seed = self.random_state if random_state is None else random_state
        t = self.split_config.get("test_size", .15) if test_size is None else test_size
        v = self.split_config.get("val_size", .15) if val_size is None else val_size
        self._require_same_split(_random_split(self._ids, t, v, seed))

    @staticmethod
    def _load_from_cache(path):
        # Only use a private cache directory, never untrusted pickle files.
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            return pickle.load(stream)

    @staticmethod
    def _save_to_cache(data, path):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            try:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        os.replace(temporary, path)

    @property
    def soap_cache(self):
        return self.cache_dir / ("soap_" + _key(self.soap_params, self.symprec) + ".pkl")

    def _graph(self, path):
        """Match the native JARVIS parser used to train the perovskites proxy."""
        from jarvis.core.atoms import Atoms
        if self.task == "perovskites":
            atoms = Atoms.from_cif(str(path), use_cif2cell=False)
        else:
            from ase.io import read
            cell = read(str(path), format="cif")
            atoms = Atoms(lattice_mat=cell.cell.array, coords=cell.get_scaled_positions(),
                          elements=cell.get_chemical_symbols(), cartesian=False)
        cfg = self.config["Models"]
        return Graph.atom_dgl_multigraph(
            atoms, id=Path(path).stem, cutoff=cfg["cutoff"], cutoff_extra=cfg["cutoff_extra"],
            atom_features="atomic_number", max_neighbors=cfg["max_neighbors"],
            compute_line_graph=True, use_canonize=cfg["use_canonize"], neighbor_strategy="k-nearest")

    def _invalidate_scores(self):
        self.influence_scores = self.pruning_mask = self.distance_matrix = None
        self._score_key = None
        self.value_cache.clear()

    def compute_uncertainties(self, force_recompute=False):
        """Score the train + val pool. ALIGNN already returns alpha > 1."""
        from scipy.special import expit
        key = _key(self.Lambda)
        if not force_recompute and key == self._unc_key and self.uncertainties is not None:
            return
        self._invalidate_scores()
        cache = self.cache_dir / f"uncertainties_{key}.pkl"
        values = None if force_recompute else self._load_from_cache(cache)
        n = len(self.structure_ids)
        if values is None:
            values = np.empty(n, dtype=np.float64)
            batch_size = int(self.config["Models"].get("batch_size", 64))
            self.model.eval()
            with torch.no_grad():
                for start in tqdm(range(0, n, batch_size), desc="Train + val uncertainty"):
                    inputs = [self._graph(p) for p in self.structure_paths[start:start+batch_size]]
                    pair = [dgl.batch(list(group)).to(self.device) for group in zip(*inputs)]
                    output = self.model(pair)
                    if not isinstance(output, (list, tuple)) or len(output) != 4:
                        raise ValueError("Expected ALIGNN outputs mu, v, alpha and beta")
                    v, alpha, beta = (a.detach().cpu().numpy().astype(np.float64).reshape(-1)
                                      for a in output[1:])
                    if any(len(a) != len(inputs) or not np.isfinite(a).all() for a in (v,alpha,beta)):
                        raise ValueError("Invalid evidential output shape or values")
                    if (v <= 0).any() or (alpha <= 1).any() or (beta <= 0).any():
                        raise ValueError("Invalid evidential distribution parameters")
                    values[start:start+len(inputs)] = expit(beta/(alpha-1) * (-1+self.Lambda/v))
            self._save_to_cache(values, cache)
        if np.shape(values) != (n,) or not np.isfinite(values).all():
            raise ValueError("Invalid uncertainty cache. Run with force_recompute=True.")
        self.uncertainties, self._unc_key = values, key

    def compute_uncertainty_influence(self, force_recompute=False):
        """Compute scores for EpsilonSearcher in joint train + val row order."""
        if self.uncertainties is None or self._unc_key != _key(self.Lambda):
            self.compute_uncertainties(force_recompute)
        if self.soap_features is None or (self._soap_key is not None and
                                          self._soap_key != _key(self.soap_params, self.symprec)):
            self.compute_structural_similarity(force_recompute)
        key = _key(self.Lambda, self.gamma, self.soap_params, self.symprec)
        if not force_recompute and self._score_key == key and self.influence_scores is not None:
            return
        self._invalidate_scores()
        cache = self.cache_dir / f"influence_{key}.pkl"
        values = None if force_recompute else self._load_from_cache(cache)
        if values is None:
            values = self.uncertainties / self.compute_weighting_factors()
            self._save_to_cache(values, cache)
        if np.shape(values) != (len(self.structure_ids),) or not np.isfinite(values).all():
            raise ValueError("Invalid influence scores")
        self.influence_scores, self._score_key = values, key

    def identify_equivalent_sites(self, structure, symprec=1e-5):
        """Return symmetry groups, using individual atoms if symmetry is undetermined."""
        import spglib
        cell = (structure.get_cell(), structure.get_scaled_positions(), structure.numbers)
        symmetry = spglib.get_symmetry_dataset(cell, symprec=symprec)
        if symmetry is None:
            labels = np.arange(len(structure))
        elif hasattr(symmetry, "equivalent_atoms"):
            labels = symmetry.equivalent_atoms
        else:
            labels = symmetry["equivalent_atoms"]
        groups = {}
        for i, site in enumerate(np.unique(labels)):
            indices = np.flatnonzero(np.asarray(labels) == site)
            groups[i] = {"indices": indices, "multiplicity": len(indices),
                         "element": structure[int(indices[0])].symbol}
        return groups

    def _soap_row(self, structure, soap):
        """Multiplicity-weighted site fingerprint in the descriptor's channel order."""
        if not all(structure.pbc):
            structure = structure.copy()
            structure.pbc = True
        values = soap.create(structure)
        if hasattr(values, "todense"):
            values = values.todense()
        if values.ndim != 2 or len(values) != len(structure):
            raise ValueError("Site-resolved SOAP requires average='off'.")
        row = np.zeros(values.shape[1], dtype=np.float64)
        for group in self.identify_equivalent_sites(structure, self.symprec).values():
            sites = values[group["indices"]]
            representative = sites[0]
            if len(sites) > 1 and not np.allclose(sites[1:], sites[0], rtol=1e-5, atol=1e-8):
                representative = sites.mean(axis=0)
            row += group["multiplicity"] * representative
        row /= len(structure)
        norm = np.linalg.norm(row)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Empty or non-finite SOAP fingerprint.")
        return row / norm

    def calculate_geometric_fingerprint(self, structure, species, r_cut=5.0,
                                        n_max=8, l_max=6, sigma=0.5):
        """Compute a dense fingerprint in an explicitly supplied species vocabulary."""
        from dscribe.descriptors import SOAP
        params = dict(self.soap_params, species=species, r_cut=r_cut,
                      n_max=n_max, l_max=l_max, sigma=sigma)
        return self._soap_row(structure, SOAP(**params))

    def compute_structural_similarity(self, force_recompute=False):
        """Build a sparse SOAP matrix in train + val order without reading test CIFs."""
        from itertools import combinations_with_replacement
        from ase.io import read
        from dscribe.descriptors import SOAP
        from scipy.sparse import csr_matrix, isspmatrix_csr

        key = _key(self.soap_params, self.symprec)
        if not force_recompute and self._soap_key == key and self.soap_features is not None:
            return
        self._invalidate_scores()
        self._soap_key = None
        ids = tuple(self.structure_ids)
        paths = self.structure_paths
        if not ids or len(paths) != len(ids):
            raise ValueError("Expected one CIF path per train/val structure.")
        if not force_recompute:
            cache = self._load_from_cache(self.soap_cache)
            if (isinstance(cache, dict) and cache.get("ids") == ids
                    and cache.get("params") == self.soap_params
                    and cache.get("symprec") == self.symprec
                    and isspmatrix_csr(cache.get("matrix"))
                    and cache["matrix"].shape[0] == len(ids)):
                self.soap_features = cache["matrix"]
                self._soap_key = key
                return

        params = dict(self.soap_params)
        params.pop("species", None)
        if params.get("average", "off") != "off":
            raise ValueError("Site-resolved SOAP requires average='off'.")
        # Construct a shared train + val vocabulary. Absent species contribute exactly
        # zero. Compute only the channels present in each structure, then map the
        # element pairs to shared columns using DScribe's own channel offsets.
        species = set()
        for path in tqdm(paths, desc="Train + val species"):
            species.update(read(str(path)).get_chemical_symbols())
        global_soap = SOAP(species=sorted(species), **params)
        width = global_soap.get_number_of_features()
        compressed = params.get("compression", {}).get("mode", "off") != "off"
        data, columns, indptr = [], [], [0]
        for path in tqdm(paths, desc="Train + val SOAP"):
            structure = read(str(path))
            if compressed:
                # Compressed modes can mix elements. Use their native layout.
                row = self._soap_row(structure, global_soap)
                col = np.arange(width, dtype=np.int32)
            else:
                present = sorted(set(structure.get_chemical_symbols()))
                local = SOAP(species=present, **params)
                row = self._soap_row(structure, local)
                col = np.empty(len(row), dtype=np.int32)
                for pair in combinations_with_replacement(present, 2):
                    target = global_soap.get_location(pair)
                    col[local.get_location(pair)] = np.arange(target.start, target.stop)
            keep = row != 0
            data.append(row[keep])
            columns.append(col[keep])
            indptr.append(indptr[-1] + len(data[-1]))

        self.soap_features = csr_matrix(
            (np.concatenate(data), np.concatenate(columns), np.asarray(indptr)),
            shape=(len(ids), width))
        del data, columns
        self.soap_features.sort_indices()
        self._soap_key = key
        self._save_to_cache({"ids": ids, "params": self.soap_params,
                             "symprec": self.symprec, "matrix": self.soap_features},
                            self.soap_cache)

    def _soap_distance_blocks(self, block_size=128):
        """Exact all-pairs Euclidean distances, densifying only a row block."""
        from scipy.sparse import issparse
        from sklearn.utils.extmath import row_norms
        features = self.soap_features
        n = features.shape[0]
        norms = row_norms(features, squared=True)
        transpose = features.T.tocsr() if issparse(features) else features.T
        for start in range(0, n, block_size):
            stop = min(start + block_size, n)
            dots = features[start:stop] @ transpose
            # A missing sparse dot product is zero similarity, not zero distance.
            distances = dots.toarray() if issparse(dots) else dots
            distances *= -2.0
            distances += norms[start:stop, None]
            distances += norms[None, :]
            np.maximum(distances, 0, out=distances)
            np.sqrt(distances, out=distances)
            distances[np.arange(stop - start), np.arange(start, stop)] = 0
            yield start, distances

    def compute_weighting_factors(self):
        """Find Euclidean nearest neighbors across the train + val pool."""
        n = self.soap_features.shape[0]
        if n == 1:
            return np.exp(-self.gamma * np.array([0.1]))
        nearest = np.empty(n, dtype=np.float64)
        for start, distances in self._soap_distance_blocks():
            stop = start + len(distances)
            distances[np.arange(len(distances)), np.arange(start, stop)] = np.inf
            nearest[start:stop] = distances.min(axis=1)
        return np.exp(-self.gamma * nearest)

    def _precompute_structural_relationships(self):
        """Only the dynamic optimizers need the full pool distance matrix."""
        n = self.soap_features.shape[0]
        k = min(n, max(2, min(10, n - 1)))
        self.distance_matrix = np.empty((n, n), dtype=np.float64)
        self.neighbor_indices = np.empty((n, k), dtype=np.intp)
        self.neighbor_distances = np.empty((n, k), dtype=np.float64)
        for start, distances in self._soap_distance_blocks():
            stop = start + len(distances)
            self.distance_matrix[start:stop] = distances
            # Put self first even when distinct structures have identical fingerprints.
            distances[np.arange(len(distances)), np.arange(start, stop)] = -1.0
            neighbors = np.argpartition(distances, k - 1, axis=1)[:, :k]
            d = np.take_along_axis(distances, neighbors, axis=1)
            order = d.argsort(axis=1)
            self.neighbor_indices[start:stop] = np.take_along_axis(neighbors, order, axis=1)
            self.neighbor_distances[start:stop] = np.take_along_axis(d, order, axis=1)
        self.neighbor_distances[:, 0] = 0
        density = self.neighbor_distances[:, 1:].mean(axis=1) if n > 1 else np.ones(1)
        self.diversity_scores = 1.0 / (density + 1e-8)
        quantiles = np.quantile(self.influence_scores, [0.2, 0.4, 0.6, 0.8])
        bins = np.searchsorted(quantiles, self.influence_scores, side="left")
        names = ("very_low", "low", "medium", "high", "very_high")
        self.influence_clusters = {name: np.flatnonzero(bins == i) for i, name in enumerate(names)}


    def fusion_dynamic_value_function(self, candidate_idx, current_selection):
        """
        FUSION Dynamic Value Function: context-aware sample value evaluation.

        Args:
            candidate_idx: Index of candidate sample
            current_selection: Current selection mask (boolean array)

        Returns:
            Dynamic value score (quality, diversity, redundancy, coverage)
        """
        selection_hash = np.packbits(current_selection).tobytes()
        cache_key      = (candidate_idx, selection_hash)

        if cache_key in self.value_cache:
            return self.value_cache[cache_key]

        base_value = -self.influence_scores[candidate_idx]

        if np.any(current_selection):
            selected_indices = np.where(current_selection)[0]
            min_distance     = np.min(self.distance_matrix[candidate_idx, selected_indices])
            avg_distance     = np.mean(self.distance_matrix[candidate_idx, :])
            diversity_bonus  = (min_distance / (avg_distance + 1e-8)) * self.diversity_scores[candidate_idx]
        else:
            diversity_bonus = self.diversity_scores[candidate_idx]

        if np.any(current_selection):
            neighbor_mask       = np.isin(self.neighbor_indices[candidate_idx],
                                          np.where(current_selection)[0])
            redundancy_penalty  = np.sum(neighbor_mask) / len(self.neighbor_indices[candidate_idx])
        else:
            redundancy_penalty = 0.0

        candidate_cluster = None
        for cluster_name, cluster_indices in self.influence_clusters.items():
            if candidate_idx in cluster_indices:
                candidate_cluster = cluster_name
                break

        if candidate_cluster and np.any(current_selection):
            cluster_indices        = self.influence_clusters[candidate_cluster]
            selected_from_cluster  = np.sum(current_selection[cluster_indices])
            representation_ratio   = selected_from_cluster / len(cluster_indices)
            coverage_bonus         = 1.0 - representation_ratio
        else:
            coverage_bonus = 0.5

        selection_ratio = np.sum(current_selection) / len(current_selection)
        if selection_ratio < 0.2:
            w_base, w_diversity, w_redundancy, w_coverage = 0.6, 0.1, 0.1, 0.2
        elif selection_ratio < 0.5:
            w_base, w_diversity, w_redundancy, w_coverage = 0.4, 0.2, 0.2, 0.2
        else:
            w_base, w_diversity, w_redundancy, w_coverage = 0.2, 0.3, 0.3, 0.2

        dynamic_value = (w_base      * base_value
                       + w_diversity * diversity_bonus
                       + w_redundancy * (-redundancy_penalty)
                       + w_coverage  * coverage_bonus)

        if len(self.value_cache) >= 10000:
            self.value_cache.clear()
        self.value_cache[cache_key] = dynamic_value
        return dynamic_value

    def fusion_incremental_constraint_check(self, candidate_idx, current_selection):
        """
        FUSION Incremental Constraint Check: fast feasibility verification.

        Returns:
            (feasible, new_avg_influence)
        """
        selected_indices = np.where(current_selection)[0]

        if len(selected_indices) == 0:
            new_avg_influence = self.influence_scores[candidate_idx]
        else:
            current_sum       = np.sum(self.influence_scores[selected_indices])
            new_avg_influence = (current_sum + self.influence_scores[candidate_idx]) / (len(selected_indices) + 1)

        return new_avg_influence <= self.epsilon, new_avg_influence

    # ------------------------------------------------------------------
    # FUSION optimization algorithms
    # ------------------------------------------------------------------

    def fusion_fast_dynamic_greedy(self, max_iterations=None):
        """
        FUSION Fast Dynamic Greedy: efficient greedy with dynamic value functions.

        Returns:
            Pruning ratio
        """
        print(f"[{ts()}] Running FUSION Fast Dynamic Greedy optimization...")

        if self.distance_matrix is None:
            self._precompute_structural_relationships()

        current_selection = np.zeros(len(self.influence_scores), dtype=bool)

        if max_iterations is None:
            max_iterations = min(1000, len(self.influence_scores) // 2)

        for iteration in tqdm(range(max_iterations), desc="FUSION Dynamic Greedy"):
            candidates = np.where(~current_selection)[0]
            if len(candidates) == 0:
                break

            best_candidate = None
            best_value     = -np.inf

            for candidate in candidates:
                feasible, _ = self.fusion_incremental_constraint_check(candidate, current_selection)
                if not feasible:
                    continue
                value = self.fusion_dynamic_value_function(candidate, current_selection)
                if value > best_value:
                    best_value     = value
                    best_candidate = candidate

            if best_candidate is None:
                break

            current_selection[best_candidate] = True

            if len(self.value_cache) > 10000:
                self.value_cache.clear()

        self.pruning_mask = current_selection
        ratio = np.sum(current_selection) / len(current_selection)
        print(f"[{ts()}] FUSION Fast Dynamic Greedy completed. Ratio: {ratio:.4f}")
        return ratio

    def fusion_adaptive_beam_search(self, beam_width=3, max_iterations=500):
        """
        FUSION Adaptive Beam Search: maintain multiple partial solutions.

        Returns:
            Pruning ratio
        """
        print(f"[{ts()}] Running FUSION Adaptive Beam Search (beam_width={beam_width})...")

        if self.distance_matrix is None:
            self._precompute_structural_relationships()

        if beam_width < 1:
            raise ValueError("beam_width must be positive")
        beam        = [np.zeros(len(self.influence_scores), dtype=bool)]
        beam_scores = [0.0]

        best_solution = None
        best_score    = -np.inf
        best_ratio    = 0.0

        for iteration in tqdm(range(max_iterations), desc="FUSION Beam Search"):
            new_beam   = []
            new_scores = []

            for sol_idx, current_solution in enumerate(beam):
                current_score = beam_scores[sol_idx]
                candidates    = np.where(~current_solution)[0]

                candidate_values = []
                for candidate in candidates:
                    feasible, _ = self.fusion_incremental_constraint_check(candidate, current_solution)
                    if feasible:
                        value = self.fusion_dynamic_value_function(candidate, current_solution)
                        candidate_values.append((candidate, value))

                if candidate_values:
                    candidate_values.sort(key=lambda x: x[1], reverse=True)

                    n_selected = np.sum(current_solution)
                    n_expand   = min(beam_width, len(candidate_values)) if n_selected < 10 \
                                 else min(max(1, beam_width // 2), len(candidate_values))

                    for i in range(n_expand):
                        candidate, value = candidate_values[i]
                        new_solution     = current_solution.copy()
                        new_solution[candidate] = True
                        new_score = current_score + value
                        new_beam.append(new_solution)
                        new_scores.append(new_score)
                        if new_score > best_score:
                            best_solution = new_solution.copy()
                            best_score    = new_score
                            best_ratio    = np.sum(new_solution) / len(new_solution)

            if new_beam:
                combined = sorted(zip(new_beam, new_scores), key=lambda x: x[1], reverse=True)
                beam        = [sol   for sol, score in combined[:beam_width]]
                beam_scores = [score for sol, score in combined[:beam_width]]
            else:
                break

            if iteration % 50 == 0:
                self.value_cache.clear()

        if best_solution is not None:
            self.pruning_mask = best_solution
            print(f"[{ts()}] FUSION Beam Search completed. Best ratio: {best_ratio:.4f}")
            return best_ratio
        else:
            print(f"[{ts()}] No feasible solution found.")
            self.pruning_mask = np.zeros(len(self.influence_scores), dtype=bool)
            return 0.0

    def fusion_enhanced_simulated_annealing(self, max_iterations=5000):
        """
        FUSION Enhanced Simulated Annealing: global optimization with dynamic value functions.

        Returns:
            Pruning ratio
        """
        print(f"[{ts()}] Running FUSION Enhanced Simulated Annealing...")

        if self.distance_matrix is None:
            self._precompute_structural_relationships()

        self.fusion_fast_dynamic_greedy(max_iterations=100)
        current_mask  = self.pruning_mask.copy()

        current_count    = np.sum(current_mask)
        current_influence = np.mean(self.influence_scores[current_mask]) if current_count > 0 else 0.0

        best_mask  = current_mask.copy()
        best_count = current_count

        rng = np.random.default_rng(self.random_state)
        temp_initial = 10.0
        temp_final   = 0.01

        print(f"[{ts()}] Initial solution: {current_count} structures, "
              f"mean influence: {current_influence:.6f}")

        for iteration in tqdm(range(max_iterations), desc="FUSION Enhanced SA"):
            progress = iteration / max_iterations
            temp     = temp_final * (temp_initial / temp_final) ** (1 - progress)

            neighbor_mask = current_mask.copy()

            if rng.random() < 0.7:
                candidates = np.where(~current_mask)[0]
                if len(candidates) > 0:
                    values = []
                    for candidate in candidates:
                        feasible, _ = self.fusion_incremental_constraint_check(candidate, current_mask)
                        if feasible:
                            value = self.fusion_dynamic_value_function(candidate, current_mask)
                            values.append((candidate, value))
                    if values:
                        values.sort(key=lambda x: x[1], reverse=True)
                        top_candidates = values[:min(5, len(values))]
                        logits = np.array([v[1] for v in top_candidates])
                        weights = np.exp((logits - logits.max()) / (temp + 1e-8))
                        weights       /= np.sum(weights)
                        chosen_idx     = rng.choice(len(top_candidates), p=weights)
                        neighbor_mask[top_candidates[chosen_idx][0]] = True
            else:
                selected_indices = np.where(current_mask)[0]
                if len(selected_indices) > 0:
                    selected_influences = self.influence_scores[selected_indices]
                    total = np.sum(selected_influences)
                    removal_probs = selected_influences / total if total > 0 else None
                    chosen_idx          = rng.choice(len(selected_indices), p=removal_probs)
                    neighbor_mask[selected_indices[chosen_idx]] = False

            neighbor_count = np.sum(neighbor_mask)
            if neighbor_count > 0:
                neighbor_influence = np.mean(self.influence_scores[neighbor_mask])
                feasible           = neighbor_influence <= self.epsilon
            else:
                neighbor_influence = 0.0
                feasible           = True

            if feasible:
                delta_e = neighbor_count - current_count
                if delta_e > 0 or (temp > temp_final and rng.random() < np.exp(delta_e / temp)):
                    current_mask      = neighbor_mask
                    current_count     = neighbor_count
                    current_influence = neighbor_influence
                    if current_count > best_count:
                        best_mask  = current_mask.copy()
                        best_count = current_count

            if iteration % 1000 == 0:
                self.value_cache.clear()

        self.pruning_mask = best_mask
        ratio = best_count / len(self.influence_scores)
        print(f"[{ts()}] FUSION Enhanced SA completed. Best ratio: {ratio:.4f}")
        return ratio


    @staticmethod
    def _positions(indices, n):
        if indices is None:
            return np.arange(n, dtype=np.intp)
        a = np.asarray(indices)
        if (a.ndim != 1 or a.dtype.kind not in "iu" or not len(a)
                or np.any(a < 0) or np.any(a >= n) or len(np.unique(a)) != len(a)):
            raise ValueError("Expected unique, in-range train/val row positions")
        return a.astype(np.intp, copy=False)

    def optimize_pruning_mask(self, indices=None, *, max_remove=None):
        """Greedy over train + val row positions. Read and write through the same map."""
        scores = self.influence_scores
        pos = self._positions(indices, len(scores))
        # Resolve ties by row position, independently of the supplied order.
        order = pos[np.lexsort((pos, scores[pos]))]
        means = np.cumsum(scores[order], dtype=np.float64) / np.arange(1, len(order)+1)
        # Round-off can make adjacent equal-score prefix means cross epsilon.
        # Choose the longest feasible prefix, not the number of feasible prefixes.
        if max_remove is not None:
            if not isinstance(max_remove, (int, np.integer)) or not 0 <= max_remove <= len(pos):
                raise ValueError("Invalid removal cap")
            means = means[:max_remove]
        valid = np.flatnonzero(means <= self.epsilon)
        count = int(valid[-1]) + 1 if valid.size else 0
        self.pruning_mask = np.zeros(len(scores), dtype=bool)
        self.pruning_mask[order[:count]] = True
        return count / len(pos)

    def _optimize(self, method, positions=None, **kwargs):
        pos = self._positions(positions, len(self.structure_ids))
        if not np.isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        if method == "greedy":
            return self.optimize_pruning_mask(pos, **kwargs)
        # Map a requested subset back to the joint pool. Test IDs have no position.
        view = self
        if positions is not None:
            view = copy.copy(self)
            view.structure_ids = [self.structure_ids[p] for p in pos]
            view.influence_scores = self.influence_scores[pos]
            view.soap_features = self.soap_features[pos]
            view.distance_matrix = None
            view.value_cache = {}
        methods = {
            "fusion_dynamic_greedy": view.fusion_fast_dynamic_greedy,
            "fusion_beam_search": view.fusion_adaptive_beam_search,
            "fusion_enhanced_sa": view.fusion_enhanced_simulated_annealing,
            "sa": view.fusion_enhanced_simulated_annealing,
        }
        if method not in methods:
            raise ValueError(f"Unknown pruning method: {method}")
        methods[method](**kwargs)
        if view is not self:
            self.pruning_mask = np.zeros(len(self.structure_ids), dtype=bool)
            self.pruning_mask[pos] = view.pruning_mask
        return int(self.pruning_mask.sum()) / len(pos)

    def simulated_annealing_optimization(self, max_iterations=10000, indices=None):
        return self._optimize("sa", positions=indices, max_iterations=max_iterations//2)

    def run(self, optimization_method="fusion_dynamic_greedy", force_recompute=False,
            indices=None, **kwargs):
        """Optional indices are train/val CIF IDs in arbitrary order."""
        positions = None
        if indices is not None:
            try:
                positions = [self._position[_int_id(i)] for i in indices]
            except KeyError as exc:
                raise ValueError(f"CIF ID {exc.args[0]} is outside the train + val pool") from exc
            positions = self._positions(positions, len(self.structure_ids))
        self.compute_uncertainties(force_recompute)
        self.compute_structural_similarity(force_recompute)
        self.compute_uncertainty_influence(force_recompute)
        ratio = self._optimize(optimization_method, positions, **kwargs)
        return dict(structure_ids=self.structure_ids.copy(), pruning_mask=self.pruning_mask.copy(),
                    uncertainties=self.uncertainties, influence_scores=self.influence_scores,
                    pruning_ratio=ratio, targets=None, soap_features=self.soap_features,
                    structure_paths=self.structure_paths.copy(), optimization_method=optimization_method)

    def generate_json_splits(self, epsilon_values, output_dir="./fusion_output",
                             test_size=None, val_size=None, random_state=None,
                             optimization_method="fusion_dynamic_greedy", **kwargs):
        """Use the checkpoint partition, rejecting any inconsistent explicit request."""
        self._check_request(random_state, test_size, val_size)
        return self._export(epsilon_values, output_dir, optimization_method, **kwargs)

    def generate_json_splits_from_predefined(self, epsilon_values, predefined_splits,
                                             output_dir="./fusion_output",
                                             optimization_method="fusion_dynamic_greedy", **kwargs):
        self._require_same_split(predefined_splits)
        return self._export(epsilon_values, output_dir, optimization_method, **kwargs)

    def _export(self, epsilon_values, output_dir, method, *, removal_caps=None, **kwargs):
        docs = {name: {"0": self.splits[name].copy()} for name in SPLITS}
        ratios = {"0": 0.0}
        model_data = {"0": {"epsilon": 0., "pruning_ratio": 0.}}
        before = len(self.structure_ids)
        for key, value in epsilon_values.items():
            key = str(key)
            if key == "0":
                continue
            if key in ratios:
                raise ValueError(f"Duplicate model key {key}")
            self.epsilon = float(value)
            options = dict(kwargs)
            if removal_caps is not None:
                options["max_remove"] = removal_caps[key]
            result = self.run(optimization_method=method, **options)
            mask = np.asarray(result["pruning_mask"])
            if mask.shape != (before,) or mask.dtype.kind != "b":
                raise ValueError("Expected one Boolean removal flag per train/val CIF")
            # Restore membership and order by CIF ID without re-splitting or
            # imposing separate per-split quotas.
            for name in ("train", "val"):
                kept = [i for i in self.splits[name] if not mask[self._position[i]]]
                if not kept:
                    raise ValueError(f"Threshold {value} would empty the {name} split")
                docs[name][key] = kept
            docs["test"][key] = self.splits["test"].copy()
            ratios[key] = int(mask.sum()) / before
            model_data[key] = {"epsilon": self.epsilon, "pruning_ratio": ratios[key]}
            print(f"Model {key}: train={len(docs['train'][key])} val={len(docs['val'][key])} "
                  f"test={len(docs['test'][key])} removed={ratios[key]:.3%}")
        folder = Path(output_dir) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True, exist_ok=False)
        meta = dict(task=self.task, optimization_method=method, total_models=len(ratios),
                    gamma=self.gamma, generated_at=datetime.now().isoformat(timespec="seconds"),
                    checkpoint_sha256=self.checkpoint_sha256, split_config=self.split_config,
                    id_type="CIF", pruning_pool=["train", "val"], pruning_pool_size=before,
                    pruning_denominator="unpruned_train_val", **{"lambda": self.Lambda})
        mapping = {"metadata": meta, "model_data": model_data}
        for name, payload in {**docs, "pruning_ratios": ratios,
                              "epsilon_ratio_mapping": mapping}.items():
            with (folder / f"{name}.json").open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, allow_nan=False)
        self.output_dir = folder
        print(f"Saved JSON splits to {folder}")
        return docs

    def generate_target_splits(self, ratios=(0., .2, .4, .6, .8),
                               output_dir="./fusion_output", force_recompute=False):
        """Remove floor(ratio * (n_train + n_val)) IDs. Break ties by pool position."""
        ratios = list(ratios)
        if not ratios or ratios[0] != 0 or any(not 0 <= r < 1 for r in ratios):
            raise ValueError("Start with the unpruned ratio 0, then use fractions below 1")
        self.compute_uncertainties(force_recompute)
        self.compute_structural_similarity(force_recompute)
        self.compute_uncertainty_influence(force_recompute)
        scores = np.sort(self.influence_scores)
        means = np.cumsum(scores, dtype=np.float64) / np.arange(1, len(scores)+1)
        caps = {str(k): int(len(scores)*Decimal(str(r))) for k, r in enumerate(ratios)}
        eps = {k: float(means[count-1]) if count else 0.0 for k, count in caps.items()}
        return self._export(eps, output_dir, "greedy", removal_caps=caps)


MAPS = FUSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yml")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--task", default="perovskites")
    parser.add_argument("--cache-dir", default="./fusion_cache")
    parser.add_argument("--output-dir", default="./FUSION_output")
    parser.add_argument("--seed", type=int, default=None, help="Optional split consistency check")
    parser.add_argument("--gamma", type=float, default=.1)
    parser.add_argument("--lambda", dest="Lambda", type=float, default=0.)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0., .2, .4, .6, .8])
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args()
    fusion = FUSION(args.config, args.checkpoint, args.data_path, args.task,
                    gamma=args.gamma, Lambda=args.Lambda, random_state=args.seed,
                    cache_dir=args.cache_dir)
    print("Checkpoint split sizes:", {k:len(v) for k, v in fusion.splits.items()})
    fusion.generate_target_splits(args.ratios, args.output_dir, args.force_recompute)


if __name__ == "__main__":
    main()
