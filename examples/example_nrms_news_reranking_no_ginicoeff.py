"""
NRMS Model — PCI Ablation Study (MIND Dataset)

This script compares:
  1. NRMS-Baseline  (vanilla NRMS, no diversity correction)
  2. NRMS+PCI       (NRMS + PCI-based category diversity reranker)

The Perspective Centration Index (PCI) measures viewpoint concentration in a
user's reading history using the Herfindahl-Hirschman Index (HHI) over news
categories.  When PCI exceeds a threshold, the NRMS+PCI reranker applies a
multiplicative penalty to items belonging to overrepresented categories,
nudging the recommendation list toward a more balanced viewpoint distribution.

Metrics evaluated:
  AUC | HitRatio@10 | NDCG@10 | Precision@10 | Recall@10 |
  ILD@10 | PCI@10 | Train (s) | Test (s)

Usage:
    1. First run: python mind_to_nrms_preprocessor.py
       (generates input files from MIND data into examples/example_news_files/)
    2. Then run: python example_nrms_news_reranking.py
"""

# ── TensorFlow / logging suppression ─────────────────────────────────────────
import tensorflow as tf
tf.get_logger().setLevel('INFO')
tf.autograph.set_verbosity(0)

import logging
tf.get_logger().setLevel(logging.ERROR)
logging.disable(logging.WARNING)

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=Warning)

# ── Standard imports ──────────────────────────────────────────────────────────
import json
import numpy as np
import pandas as pd
import sys
from collections import Counter

# Use local cornac instead of installed site-packages (has custom metrics/models)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
try:
    import cornac_local_src as _cornac_local
    sys.modules.setdefault('cornac', _cornac_local)
except ImportError:
    pass

from cornac.data import Reader
from cornac.eval_methods import BaseMethod
from cornac.experiment.experiment import Experiment

# Accuracy metrics
from cornac.metrics import AUC, HitRatio, NDCG, Precision, Recall

# Diversity metrics
from cornac.metrics import ILD, PCI

# Dataset utilities
from cornac.datasets import mind as mind

# Recommender model
from cornac.models import NRMS

# Reranker base class
from cornac.rerankers import ReRanker

# =============================================================================
# Configuration
# =============================================================================
TOP_K = 5   # Cutoff for all ranking metrics and recommendation list size


# =============================================================================
# PCIReRanker — PCI-based post-processing reranker
# =============================================================================

class PCIReRanker(ReRanker):
    """PCI-aware post-processing reranker for the NRMS+PCI ablation study.

    After NRMS scores items, this reranker:
      1. Computes PCI (HHI over categories) from the user's interaction history.
      2. If PCI > threshold AND history length >= min_history, applies a
         multiplicative penalty to items in over-represented categories.
         The penalty is proportional to the degree of over-representation:
             score_j /= (overrep_ratio ** penalty_weight)
         where overrep_ratio = actual_proportion / expected_uniform_proportion.
      3. Re-sorts by adjusted scores and returns the top-k items.

    Parameters
    ----------
    name : str
        Name shown in the experiment results table (default: "NRMS+PCI").
    item_dataframe : pd.DataFrame
        DataFrame indexed by cornac integer item IDs with a column named
        `category_column`.
    category_column : str
        Column in `item_dataframe` holding the news category string.
    top_k : int
        Number of items to return after reranking.
    pool_size : int
        Candidate pool size passed to the base ReRanker (-1 = all items).
    threshold : float
        PCI value above which the diversity penalty is triggered (τ).
    penalty_weight : float
        Exponent controlling the strength of the penalty (λ).
    min_history : int
        Minimum number of history items required to compute a meaningful PCI.
    user_item_history : dict
        {raw_user_id: [raw_item_ids]} — pre-training reading history.
    rerankers_item_pool : list
        Raw item IDs that define the impression pool to rerank within.
    """

    def __init__(
        self,
        name="NRMS+PCI",
        item_dataframe=None,
        category_column="category",
        top_k=10,
        pool_size=-1,
        threshold=0.5,
        penalty_weight=2.0,
        min_history=5,
        user_item_history=None,
        rerankers_item_pool=None,
    ):
        super().__init__(
            name=name,
            item_dataframe=item_dataframe,
            diversity_dimension=[category_column],
            top_k=top_k,
            pool_size=pool_size,
            user_item_history=user_item_history,
            rerankers_item_pool=rerankers_item_pool,
        )
        self.category_column = category_column
        self.threshold = threshold
        self.penalty_weight = penalty_weight
        self.min_history = min_history

    # ------------------------------------------------------------------
    def _compute_pci(self, history_items):
        """HHI over news categories present in `history_items`.

        PCI = Σ (count_c / total)²  for each category c.
        Returns 0.0 if no categories can be resolved.
        """
        categories = []
        for iid in history_items:
            if (
                self.item_dataframe is not None
                and iid in self.item_dataframe.index
            ):
                cat = self.item_dataframe.at[iid, self.category_column]
                if pd.notna(cat):
                    categories.append(cat)
        if not categories:
            return 0.0
        counts = Counter(categories)
        total = len(categories)
        return sum((c / total) ** 2 for c in counts.values())

    # ------------------------------------------------------------------
    def rerank(
        self,
        user_idx,
        interaction_history=None,
        candidate_items=None,
        prediction_scores=None,
        filtering_rules=None,
        **kwargs,
    ):
        """PCI-aware reranking for a single user."""
        # ── 1. Parent setup: candidate_items / scores / history ──────────────
        super().rerank(
            user_idx, interaction_history, candidate_items,
            prediction_scores, filtering_rules, **kwargs
        )

        # ── 2. Filter already-seen and out-of-pool items ─────────────────────
        self.execute_filters(user_idx, filtering_rules)
        self.filter_items_in_additional_history(user_idx)

        items = list(self.candidate_items[user_idx])
        if not items:
            self.ranked_items[user_idx] = np.array([], dtype=int)
            return self.ranked_items[user_idx]

        # ── 3. Build score array from NRMS prediction scores ─────────────────
        if prediction_scores is not None and candidate_items is not None:
            score_dict = {
                int(item): float(sc)
                for item, sc in zip(candidate_items, prediction_scores)
            }
            scores = np.array(
                [score_dict.get(int(i), 0.0) for i in items], dtype=float
            )
        else:
            # Fallback: items are already rank-ordered; use reverse-rank proxy
            scores = np.arange(len(items), 0, -1, dtype=float)

        # ── 4. Compute PCI from user history ─────────────────────────────────
        user_history = self.user_history.get(user_idx, [])
        pci_val = self._compute_pci(user_history)

        # ── 5. Apply category penalty when PCI exceeds threshold ─────────────
        if pci_val > self.threshold and len(user_history) >= self.min_history:
            cat_counts = Counter()
            for iid in user_history:
                if (
                    self.item_dataframe is not None
                    and iid in self.item_dataframe.index
                ):
                    cat = self.item_dataframe.at[iid, self.category_column]
                    if pd.notna(cat):
                        cat_counts[cat] += 1

            if cat_counts:
                total_hist = sum(cat_counts.values())
                expected = 1.0 / len(cat_counts)   # uniform share per category
                for j, iid in enumerate(items):
                    if (
                        self.item_dataframe is not None
                        and iid in self.item_dataframe.index
                    ):
                        cat = self.item_dataframe.at[iid, self.category_column]
                        if pd.notna(cat) and cat in cat_counts:
                            actual_prop = cat_counts[cat] / total_hist
                            if actual_prop > expected:
                                overrep = actual_prop / expected
                                scores[j] /= (overrep ** self.penalty_weight)

        # ── 6. Sort by adjusted scores, keep top_k ───────────────────────────
        ranked_indices = np.argsort(-scores)
        ranked_items = np.array(items)[ranked_indices][: self.top_k]
        self.ranked_items[user_idx] = ranked_items
        return ranked_items


# =============================================================================
# Main — NRMS-Baseline vs NRMS+PCI ablation study
# =============================================================================

def main():
    print("=" * 70)
    print("NRMS MODEL — PCI ABLATION STUDY (MIND DATASET)")
    print("Comparing: NRMS-Baseline  vs  NRMS+PCI")
    print("=" * 70)
    print()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    news_files_dir = os.path.join(current_dir, "example_news_files")
    output_dir = os.path.join(current_dir, "output_nrms_reranking_result")

    # ── Data paths ────────────────────────────────────────────────────────────
    train_uir_path   = os.path.join(news_files_dir, "example_training_graph_uir_top3.csv")
    test_uir_path    = os.path.join(news_files_dir, "example_impression_test_uir.csv")
    article_pool_path= os.path.join(news_files_dir, "example_article.csv")
    user_history_path= os.path.join(news_files_dir, "example_user_history.json")
    title_dict_path  = os.path.join(news_files_dir, "example_title.json")
    word_dict_path   = os.path.join(news_files_dir, "word_index_dict.json")
    word_emb_path    = os.path.join(news_files_dir, "embedding_matrix.npy")
    sentiment_path   = os.path.join(news_files_dir, "example_sentiment.json")
    category_path    = os.path.join(news_files_dir, "example_category.json")
    party_path       = os.path.join(news_files_dir, "example_party.json")

    # ── Load feedback ─────────────────────────────────────────────────────────
    print("Loading feedback data...")
    feedback_train = mind.load_feedback(fpath=train_uir_path)
    feedback_test  = mind.load_feedback(fpath=test_uir_path)
    print(f"  Train interactions : {len(feedback_train)}")
    print(f"  Test  interactions : {len(feedback_test)}")

    # Impression pool (used to restrict reranking to known candidate articles)
    impression_items_df  = pd.read_csv(article_pool_path, dtype={"id": str})
    impression_iid_list  = impression_items_df["id"].tolist()

    # User pre-training reading history (raw IDs)
    with open(user_history_path, "r") as f:
        user_item_history = json.load(f)

    # ── Train / test split ────────────────────────────────────────────────────
    print("\nCreating train/test split...")
    rs = BaseMethod.from_splits(
        train_data=feedback_train,
        test_data=feedback_test,
        exclude_unknowns=False,
        verbose=True,
        rating_threshold=0.5,
    )

    # ── NRMS model ────────────────────────────────────────────────────────────
    print("\nInitializing NRMS model...")
    nrms_model = NRMS(
        wordEmb_file   =word_emb_path,
        wordDict_file  =word_dict_path,
        newsTitle_file =title_dict_path,
        userHistory    =user_item_history,
        epochs         =20,
        head_num       =16,
        head_dim       =16,
        npratio        =6,
        history_size   =50,
        title_size     =30,
        batch_size     =64,
        seed           =42,
    )
    print("[OK] NRMS model initialized")

    # ── Article feature loading ───────────────────────────────────────────────
    print("\nLoading article features...")
    sentiment      = mind.load_sentiment(fpath=sentiment_path)
    category       = mind.load_category(fpath=category_path)
    category_multi = mind.load_category_multi(fpath=category_path)
    entities_nop   = mind.load_entities(fpath=party_path, keep_empty=True)

    Item_sentiment     = mind.build(data=sentiment,      id_map=rs.global_iid_map)
    Item_category      = mind.build(data=category,       id_map=rs.global_iid_map)
    Item_category_vec  = mind.build(data=category_multi, id_map=rs.global_iid_map)
    print(f"  Articles with category : {len(Item_category)}")
    print(f"  Articles with sentiment: {len(Item_sentiment)}")

    # ── Item feature dict for ILD@10 ──────────────────────────────────────────
    # One-hot encoded category vector (matches NRMS example convention)
    item_feature_ild = Item_category_vec   # {cornac_int_idx: one_hot_array}

    # ── Item categories dict for PCI@10 ───────────────────────────────────────
    item_categories_pci = Item_category    # {cornac_int_idx: category_string}

    # ── item_dataframe for PCIReRanker ────────────────────────────────────────
    # Build a DataFrame indexed by cornac integer IDs so the reranker
    # can look up category by integer index.
    pci_item_df = pd.Series(Item_category).to_frame("category")
    # pd.Series from a dict preserves integer keys → integer index ✓

    # ── PCI reranker (NRMS+PCI) ───────────────────────────────────────────────
    print("\nInitializing PCIReRanker (NRMS+PCI)...")
    pci_reranker = PCIReRanker(
        name              ="NRMS+PCI",
        item_dataframe    =pci_item_df,
        category_column   ="category",
        top_k             =TOP_K,
        pool_size         =-1,
        threshold         =0.5,     # τ: trigger when PCI > 0.5
        penalty_weight    =2.0,     # λ: penalty exponent for overrepresented categories
        min_history       =5,       # minimum history length to compute PCI
        user_item_history =user_item_history,
        rerankers_item_pool=impression_iid_list,
    )
    print("[OK] PCIReRanker initialized")
    print(f"     threshold={pci_reranker.threshold}, "
          f"penalty_weight={pci_reranker.penalty_weight}, "
          f"min_history={pci_reranker.min_history}")

    # ── Evaluation metrics ────────────────────────────────────────────────────
    # Required: AUC | HitRatio@10 | NDCG@10 | Precision@10 | Recall@10 |
    #           ILD@10 | PCI@10 | Train(s) | Test(s)
    # Train(s) and Test(s) are reported automatically by cornac.Experiment.
    print("\nSetting up evaluation metrics...")
    metrics = [
        AUC(),
        HitRatio(k=TOP_K),
        NDCG(k=TOP_K),
        Precision(k=TOP_K),
        Recall(k=TOP_K),
        ILD(name=f"ILD@{TOP_K}", item_feature=item_feature_ild, k=TOP_K),
        PCI(item_categories=item_categories_pci, k=TOP_K),
    ]
    print(f"[OK] Metrics: AUC | HitRatio@{TOP_K} | NDCG@{TOP_K} | Precision@{TOP_K} | Recall@{TOP_K} | ILD@{TOP_K} | PCI@{TOP_K}")

    # ── Run ablation experiment ───────────────────────────────────────────────
    # Passing pci_reranker as a static reranker produces two rows in the
    # results table:
    #   - "NRMS"       → baseline (vanilla NRMS, no PCI reranking)
    #   - "NRMS+PCI"   → NRMS recommendations re-ranked by PCIReRanker
    print()
    print("=" * 70)
    print("RUNNING ABLATION: NRMS-Baseline  vs  NRMS+PCI")
    print("=" * 70)

    Experiment(
        eval_method =rs,
        models      =[nrms_model],
        metrics     =metrics,
        rerankers   ={"static": [pci_reranker]},
        user_based  =True,
        save_dir    =output_dir,
    ).run()

    print()
    print("=" * 70)
    print("ABLATION EXPERIMENT COMPLETED")
    print("=" * 70)
    print(f"Results saved to: {output_dir}")
    print()
    print("Interpretation:")
    print("  NRMS-Baseline  — standard neural news ranking, no viewpoint correction")
    print("  NRMS+PCI       — same NRMS scores, then PCI penalty applied at rerank time")
    print()
    print("Expected outcome:")
    print("  - NRMS+PCI should have LOWER PCI@10  (less viewpoint concentration)")
    print("  - NRMS+PCI should have HIGHER ILD@10  (more intra-list diversity)")
    print("  - Accuracy metrics (AUC, NDCG, HR, P, R) may decrease slightly")
    print("    due to the diversity-accuracy trade-off introduced by PCI.")


if __name__ == "__main__":
    main()
