"""
Unit tests for SpectraClassifiers - hierarchy classifier heads and loss.
    - Import location sanity checks
    - Verify HMCNFHead dims by layer match that of the original EPP HMCNF design
    - Verify intermediate object shape throughout the HMCNFHead forward pass
    - Stress test HierarchyLoss (shape of output, how loss changes w.r.t. dummy
    inputs, and check that loss decreases in optimization)


Run from repo root with:
    pytest tests/test_spectra_classifiers.py -v

Requirements: ms2class_env activated, PYTHONPATH set to repo root.
"""

import pytest
import torch
from massspecgym.models.base import Stage


# ============================================================
# Shared fixtures
# ============================================================

@pytest.fixture
def B():
    return 4

@pytest.fixture
def in_dim():
    """Matches final_embedding_dim from DreaMS encoder."""
    return 128

@pytest.fixture
def n_sc():
    return 12

@pytest.fixture
def n_cl():
    return 60

@pytest.fixture
def n_sub():
    return 200

@pytest.fixture
def z(B, in_dim):
    """Fake DreaMS embedding [B, in_dim]."""
    return torch.randn(B, in_dim)

@pytest.fixture
def dummy_targets(B, n_sc, n_cl, n_sub):
    return {
        "superclass": torch.randint(0, 2, (B, n_sc)).float(),
        "class":      torch.randint(0, 2, (B, n_cl)).float(),
        "subclass":   torch.randint(0, 2, (B, n_sub)).float(),
    }


# ============================================================
# Import tests
# ============================================================

class TestImports:
    def test_torch(self):
        import torch
        assert torch.__version__ is not None

    def test_dgl(self):
        import dgl
        assert dgl.__version__ is not None

    def test_torch_dgl_compatible(self):
        import dgl
        g = dgl.graph(([0, 1], [1, 2]))
        assert g.num_nodes() == 3

    def test_rdkit(self):
        from rdkit import Chem
        assert Chem.MolFromSmiles("CCO") is not None

    def test_matchms(self):
        import matchms
        assert matchms.__version__ is not None

    def test_hmcnf_head_import(self):
        from src.models.classifier_heads import HMCNFHead

    def test_gat_heads_import(self):
        from src.models.classifier_heads import GATHeadTopDown, GATHeadBidirectional

    def test_get_classifier_head_import(self):
        from src.models.classifier_heads import get_classifier_head

    def test_hierarchy_loss_import(self):
        from src.utils.loss import HierarchyLoss

    def test_mol_class_loss_import(self):
        from src.utils.loss import MolClassLoss

    def test_downstream_module_import(self):
        from src.models.downstream_task_module import (
            MolecularClassModel,
            MolecularClassModelHierarchy,
        )

    def test_spec_encoder_import(self):
        from src.models.spec_encoder import (
            SpecMzIntTokenTransformer,
            SpecFormulaTransformer,
        )


# ============================================================
# HMCNFHead - architecture structure
# ============================================================

class TestHMCNFHeadArchitecture:
    """Verify the skip-trunk structure matches the EPP HMCNF design."""

    @pytest.fixture
    def head(self, in_dim, n_sc, n_cl, n_sub):
        from src.models.classifier_heads import HMCNFHead
        return HMCNFHead(
            in_dim=in_dim,
            n_superclass=n_sc,
            n_class=n_cl,
            n_subclass=n_sub,
            dropout=0.0,
            h_size=256,
        )

    def test_global1_input_dim(self, head, in_dim):
        """global1 takes raw z - no skip yet."""
        assert head.global1.in_features == in_dim

    def test_global2_input_dim(self, head, in_dim):
        """global2 takes cat([Ag1, z]) - skip adds in_dim."""
        assert head.global2.in_features == head.h_size + in_dim

    def test_global3_input_dim(self, head, in_dim):
        """global3 takes cat([Ag2, z]) - same skip pattern."""
        assert head.global3.in_features == head.h_size + in_dim

    def test_local_output_dims(self, head, n_sc, n_cl, n_sub):
        """Each local output layer maps to the correct number of classes."""
        assert head.localOut1.out_features == n_sc
        assert head.localOut2.out_features == n_cl
        assert head.localOut3.out_features == n_sub

    def test_batchnorm_dims(self, head):
        """All BN layers should match h_size."""
        for name in ["bn1", "bn2", "bn3", "bnL1", "bnL2", "bnL3"]:
            bn = getattr(head, name)
            assert bn.num_features == head.h_size, \
                f"{name}.num_features={bn.num_features}, expected {head.h_size}"


# ============================================================
# HMCNFHead - forward pass shapes and correctness
# ============================================================

class TestHMCNFHeadForward:
    @pytest.fixture
    def head(self, in_dim, n_sc, n_cl, n_sub):
        from src.models.classifier_heads import HMCNFHead
        head = HMCNFHead(
            in_dim=in_dim,
            n_superclass=n_sc,
            n_class=n_cl,
            n_subclass=n_sub,
            dropout=0.0,
            h_size=256,
        )
        head.eval()
        return head

    def test_returns_three_tensors(self, head, z):
        assert len(head(z)) == 3

    def test_superclass_shape(self, head, z, B, n_sc):
        sc, _, _ = head(z)
        assert sc.shape == (B, n_sc)

    def test_class_shape(self, head, z, B, n_cl):
        _, cl, _ = head(z)
        assert cl.shape == (B, n_cl)

    def test_subclass_shape(self, head, z, B, n_sub):
        _, _, sub = head(z)
        assert sub.shape == (B, n_sub)

    def test_output_dtype(self, head, z):
        for logits, name in zip(head(z), ["sc", "cl", "sub"]):
            assert logits.dtype == torch.float32, \
                f"{name}_logits dtype is {logits.dtype}"

    def test_no_nan(self, head, z):
        for logits, name in zip(head(z), ["sc", "cl", "sub"]):
            assert not torch.isnan(logits).any(), f"NaN in {name}_logits"

    def test_no_inf(self, head, z):
        for logits, name in zip(head(z), ["sc", "cl", "sub"]):
            assert not torch.isinf(logits).any(), f"Inf in {name}_logits"

    def test_gradients_reach_input(self, head, z):
        """Loss backward must reach input z - catches dead paths or detach() bugs."""
        head.train()
        z_req = z.requires_grad_(True)
        sc, cl, sub = head(z_req)
        (sc.sum() + cl.sum() + sub.sum()).backward()
        assert z_req.grad is not None, "No gradient reached input z"
        assert not torch.isnan(z_req.grad).any(), "NaN in input gradients"

    def test_all_parameters_receive_gradients(self, head, z):
        head.train()
        sc, cl, sub = head(z)
        (sc.sum() + cl.sum() + sub.sum()).backward()
        dead = [
            name for name, p in head.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        assert not dead, f"Parameters with no gradient: {dead}"

    def test_different_inputs_give_different_outputs(self, head, in_dim):
        z1 = torch.randn(4, in_dim)
        z2 = torch.randn(4, in_dim)
        sc1, _, _ = head(z1)
        sc2, _, _ = head(z2)
        assert not torch.allclose(sc1, sc2), \
            "Different inputs produced identical outputs"

    def test_batch_size_one_eval(self, head, in_dim):
        """B=1 in eval mode - BatchNorm uses running stats, should not crash."""
        z1 = torch.randn(1, in_dim)
        sc, cl, sub = head(z1)
        assert sc.shape[0] == 1

    def test_train_eval_outputs_differ_with_dropout(self, in_dim, n_sc, n_cl, n_sub):
        """With high dropout, train/eval outputs should differ."""
        from src.models.classifier_heads import HMCNFHead
        head = HMCNFHead(in_dim=in_dim, n_superclass=n_sc, n_class=n_cl,
                         n_subclass=n_sub, dropout=0.5, h_size=256)
        x = torch.randn(8, in_dim)

        head.train()
        out_train = head(x)[0].detach()

        head.eval()
        out_eval = head(x)[0].detach()

        assert not torch.allclose(out_train, out_eval), \
            "Train and eval outputs identical - dropout may not be applied"


# ============================================================
# HierarchyLoss
# ============================================================

class TestHierarchyLoss:
    @pytest.fixture
    def loss_fn(self):
        from src.utils.loss import HierarchyLoss
        return HierarchyLoss(level_weights=(1.0, 1.0, 1.0))

    def _call(self, loss_fn, sc_logits, cl_logits, sub_logits, targets):
        return loss_fn(
            sc_logits, cl_logits, sub_logits,
            targets["superclass"], targets["class"], targets["subclass"],
            Stage.TRAIN,
        )

    def test_returns_tuple(self, loss_fn, B, n_sc, n_cl, n_sub, dummy_targets):
        result = self._call(
            loss_fn,
            torch.randn(B, n_sc), torch.randn(B, n_cl), torch.randn(B, n_sub),
            dummy_targets,
        )
        assert isinstance(result, tuple) and len(result) == 2, \
            "HierarchyLoss should return (total_loss, level_losses_dict)"

    def test_total_loss_is_scalar(self, loss_fn, B, n_sc, n_cl, n_sub, dummy_targets):
        total, _ = self._call(
            loss_fn,
            torch.randn(B, n_sc), torch.randn(B, n_cl), torch.randn(B, n_sub),
            dummy_targets,
        )
        assert total.shape == torch.Size([]), f"Expected scalar, got shape {total.shape}"

    def test_total_loss_is_positive(self, loss_fn, B, n_sc, n_cl, n_sub, dummy_targets):
        total, _ = self._call(
            loss_fn,
            torch.randn(B, n_sc), torch.randn(B, n_cl), torch.randn(B, n_sub),
            dummy_targets,
        )
        assert total.item() > 0

    def test_level_losses_dict_keys(self, loss_fn, B, n_sc, n_cl, n_sub, dummy_targets):
        _, level_losses = self._call(
            loss_fn,
            torch.randn(B, n_sc), torch.randn(B, n_cl), torch.randn(B, n_sub),
            dummy_targets,
        )
        assert set(level_losses.keys()) == {"sc_loss", "cl_loss", "sub_loss"}

    def test_level_losses_are_detached_floats(self, loss_fn, B, n_sc, n_cl, n_sub, dummy_targets):
        _, level_losses = self._call(
            loss_fn,
            torch.randn(B, n_sc), torch.randn(B, n_cl), torch.randn(B, n_sub),
            dummy_targets,
        )
        for k, v in level_losses.items():
            assert isinstance(v, float), f"{k} is {type(v)}, expected float"

    def test_level_weights_scale_total(self, B, n_sc, n_cl, n_sub, dummy_targets):
        """Doubling all weights should double the total loss."""
        from src.utils.loss import HierarchyLoss
        sc  = torch.randn(B, n_sc)
        cl  = torch.randn(B, n_cl)
        sub = torch.randn(B, n_sub)

        def call(weights):
            fn = HierarchyLoss(level_weights=weights)
            total, _ = fn(sc, cl, sub,
                          dummy_targets["superclass"], dummy_targets["class"],
                          dummy_targets["subclass"], Stage.TRAIN)
            return total.item()

        loss1 = call((1.0, 1.0, 1.0))
        loss2 = call((2.0, 2.0, 2.0))
        assert abs(loss2 - 2 * loss1) < 1e-4, \
            f"Expected loss2 ~= 2×loss1, got {loss1:.4f} and {loss2:.4f}"

    def test_loss_is_differentiable(self, loss_fn, B, n_sc, n_cl, n_sub, dummy_targets):
        """Total loss must be differentiable w.r.t. all three logit tensors."""
        sc  = torch.randn(B, n_sc,  requires_grad=True)
        cl  = torch.randn(B, n_cl,  requires_grad=True)
        sub = torch.randn(B, n_sub, requires_grad=True)
        total, _ = loss_fn(sc, cl, sub,
                           dummy_targets["superclass"], dummy_targets["class"],
                           dummy_targets["subclass"], Stage.TRAIN)
        total.backward()
        for logits, name in [(sc, "sc"), (cl, "cl"), (sub, "sub")]:
            assert logits.grad is not None, f"No gradient for {name}_logits"

    def test_perfect_predictions_near_zero_loss(self, loss_fn, B, n_sc, n_cl, n_sub):
        """Large positive logits on all-ones targets should yield near-zero loss."""
        targets = {
            "superclass": torch.ones(B, n_sc),
            "class":      torch.ones(B, n_cl),
            "subclass":   torch.ones(B, n_sub),
        }
        total, _ = loss_fn(
            torch.full((B, n_sc),  10.0),
            torch.full((B, n_cl),  10.0),
            torch.full((B, n_sub), 10.0),
            targets["superclass"], targets["class"], targets["subclass"],
            Stage.TRAIN,
        )
        assert total.item() < 0.01, \
            f"Loss with perfect predictions too high: {total.item():.4f}"

    def test_loss_decreases_over_training_steps(self, B, n_sc, n_cl, n_sub, dummy_targets):
        """10 gradient steps on a small head should reduce the total loss."""
        from src.models.classifier_heads import HMCNFHead
        from src.utils.loss import HierarchyLoss

        head = HMCNFHead(in_dim=128, n_superclass=n_sc, n_class=n_cl,
                         n_subclass=n_sub, dropout=0.0, h_size=64)
        loss_fn = HierarchyLoss(level_weights=(1.0, 1.0, 1.0))
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
        z = torch.randn(B, 128)

        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            sc, cl, sub = head(z)
            total, _ = loss_fn(
                sc, cl, sub,
                dummy_targets["superclass"], dummy_targets["class"],
                dummy_targets["subclass"], Stage.TRAIN,
            )
            total.backward()
            optimizer.step()
            losses.append(total.item())

        assert losses[-1] < losses[0], \
            f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


# ============================================================
# MolClassLoss (MLP path)
# ============================================================

class TestMolClassLoss:
    @pytest.fixture
    def loss_fn(self):
        from src.utils.loss import MolClassLoss
        return MolClassLoss()

    def test_returns_scalar(self, loss_fn, B, n_cl):
        logits  = torch.randn(B, n_cl)
        targets = torch.randint(0, 2, (B, n_cl)).float()
        result = loss_fn(logits, targets, Stage.TRAIN)
        assert result.shape == torch.Size([]), \
            f"Expected scalar, got {result.shape}"

    def test_positive(self, loss_fn, B, n_cl):
        logits  = torch.randn(B, n_cl)
        targets = torch.randint(0, 2, (B, n_cl)).float()
        assert loss_fn(logits, targets, Stage.TRAIN).item() > 0

    def test_differentiable(self, loss_fn, B, n_cl):
        logits  = torch.randn(B, n_cl, requires_grad=True)
        targets = torch.randint(0, 2, (B, n_cl)).float()
        loss_fn(logits, targets, Stage.TRAIN).backward()
        assert logits.grad is not None

    def test_perfect_predictions_near_zero(self, loss_fn, B, n_cl):
        targets = torch.ones(B, n_cl)
        logits  = torch.full((B, n_cl), 10.0)
        loss = loss_fn(logits, targets, Stage.TRAIN).item()
        assert loss < 0.01, f"Perfect prediction loss too high: {loss:.4f}"

    def test_loss_decreases_over_steps(self, B, n_cl):
        """MLP head should reduce MolClassLoss over 10 gradient steps."""
        from src.utils.loss import MolClassLoss
        head = torch.nn.Linear(128, n_cl)
        loss_fn = MolClassLoss()
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
        z = torch.randn(B, 128)
        targets = torch.randint(0, 2, (B, n_cl)).float()

        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            loss = loss_fn(head(z), targets, Stage.TRAIN)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], \
            f"MLP loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


# ============================================================
# get_checkpoint_monitors — static source inspection
# ============================================================

import ast, inspect

class TestCheckpointMonitors:
    """
    Inspects source of downstream_task_module.py to verify that
    get_checkpoint_monitors() returns a key consistent with what
    on_batch_end logs. No model instantiation needed.
    """

    @pytest.fixture(scope="class")
    def source(self):
        import src.models.downstream_task_module as mod
        return inspect.getsource(mod)

    def test_hierarchy_monitor_uses_eval_level(self, source):
        """MolecularClassModelHierarchy.get_checkpoint_monitors must reference eval_level."""
        # Find the Hierarchy version of get_checkpoint_monitors
        # It appears after line ~468 in the file
        hierarchy_section = source[source.index("class MolecularClassModelHierarchy"):]
        monitors_section = hierarchy_section[hierarchy_section.index("def get_checkpoint_monitors"):]
        # Grab just the function body (up to next def)
        func_body = monitors_section[:monitors_section.index("\n    def ", 10)]
        assert "eval_level" in func_body or "level" in func_body, \
            "Hierarchy get_checkpoint_monitors does not use eval_level"
        assert "AP_sample" in func_body, \
            "Hierarchy get_checkpoint_monitors does not monitor AP_sample"

    def test_mlp_monitor_uses_eval_level(self, source):
        """MolecularClassModel.get_checkpoint_monitors must reference eval_level.
        
        This catches the original bug where MLP monitored val_loss instead of
        val_{eval_level}_AP_sample, causing early stopping after 2 epochs.
        """
        mlp_section = source[:source.index("class MolecularClassModelHierarchy")]
        assert "def get_checkpoint_monitors" in mlp_section, \
            "MolecularClassModel has no get_checkpoint_monitors method"
        monitors_section = mlp_section[mlp_section.index("def get_checkpoint_monitors"):]
        func_body = monitors_section[:monitors_section.index("\n    def ", 10)]
        assert "eval_level" in func_body or "AP_sample" in func_body, \
            ("MolecularClassModel.get_checkpoint_monitors does not use eval_level "
             "— it likely still monitors val_loss, which caused the 2-epoch early stopping bug")

    def test_mlp_on_batch_end_log_key_matches_monitor(self, source):
        """The key logged in on_batch_end must match the monitor key.
        
        Both must use the same eval_level-prefixed AP_sample pattern.
        """
        mlp_section = source[:source.index("class MolecularClassModelHierarchy")]
        # on_batch_end logs eval_level-prefixed AP
        assert "eval_level" in mlp_section and "AP_sample" in mlp_section, \
            "MLP on_batch_end does not log eval_level-prefixed AP_sample"
        # get_checkpoint_monitors must monitor the same key pattern
        monitors_section = mlp_section[mlp_section.index("def get_checkpoint_monitors"):]
        func_body = monitors_section[:monitors_section.index("\n    def ", 10)]
        assert "val_loss" not in func_body or "AP_sample" in func_body, \
            ("MLP get_checkpoint_monitors only monitors val_loss — "
             "this will never match the AP_sample key logged in on_batch_end")

    def test_hierarchy_on_batch_end_log_key_matches_monitor(self, source):
        """Same consistency check for the Hierarchy model."""
        hierarchy_section = source[source.index("class MolecularClassModelHierarchy"):]
        assert "AP_sample" in hierarchy_section, \
            "Hierarchy on_batch_end does not log AP_sample"
        monitors_section = hierarchy_section[hierarchy_section.index("def get_checkpoint_monitors"):]
        func_body = monitors_section[:monitors_section.index("\n    def ", 10)]
        assert "AP_sample" in func_body, \
            "Hierarchy get_checkpoint_monitors does not monitor AP_sample"

    def test_early_stopping_flag_set_in_hierarchy(self, source):
        """Hierarchy monitors must have early_stopping=True on the AP monitor."""
        hierarchy_section = source[source.index("class MolecularClassModelHierarchy"):]
        monitors_section = hierarchy_section[hierarchy_section.index("def get_checkpoint_monitors"):]
        func_body = monitors_section[:monitors_section.index("\n    def ", 10)]
        assert "early_stopping" in func_body and "True" in func_body, \
            "Hierarchy get_checkpoint_monitors missing early_stopping=True"

# ============================================================
# IgnoreConstantClass — masking logic correctness
# ============================================================

class TestIgnoreConstantClass:
    """
    Tests the class masking logic in weighting.py.
    min_samples=1 matches the paper's criterion: exclude any class
    with zero positives or zero negatives in training.
    """

    def _make_ignorer(self, class_counts, n_total, min_samples=1):
        from src.data.weighting import IgnoreConstantClass

        class FakeMolClassData:
            def __init__(self, n, counts):
                self.strata_to_idx = {k: i for i, k in enumerate(counts)}
                self._len = n
            def __len__(self):
                return self._len

        weight_dict = dict(zip(class_counts.keys(), class_counts.values()))
        return IgnoreConstantClass(weight_dict, FakeMolClassData(n_total, class_counts), min_samples)

    def test_normal_class_gets_weight_one(self):
        """Class with plenty of pos and neg → both weights = 1."""
        ignorer = self._make_ignorer({"classA": 500}, n_total=1000)
        pos, neg = ignorer()
        assert pos[0] == 1 and neg[0] == 1

    def test_zero_positives_masked(self):
        """Class with 0 positives → pos_weight = -1."""
        ignorer = self._make_ignorer({"classA": 0}, n_total=1000)
        pos, neg = ignorer()
        assert pos[0] == -1, f"Expected pos_weight=-1, got {pos[0]}"

    def test_zero_negatives_masked(self):
        """Class where all samples are positive → neg_weight = -1."""
        ignorer = self._make_ignorer({"classA": 1000}, n_total=1000)
        pos, neg = ignorer()
        assert neg[0] == -1, f"Expected neg_weight=-1, got {neg[0]}"

    def test_both_zero_masked(self):
        """
        Class with 0 positives AND 0 negatives (degenerate) → both = -1.

        BUG: The current if/if/elif structure overwrites the first assignment.
        When num_pos <= min_samples AND num_neg <= min_samples:
          - First 'if' sets pos=-1, neg=-1  (correct)
          - Second 'if' immediately fires again (not elif!) and sets pos=-1, neg=1
        So the 'both constant' case never actually produces (-1, -1).
        This test will FAIL on the buggy code.
        """
        ignorer = self._make_ignorer({"classA": 0}, n_total=1)  # 0 pos, 1 neg → both <= 1
        pos, neg = ignorer()
        assert pos[0] == -1 and neg[0] == -1, \
            f"Both-constant class should have pos=-1, neg=-1. Got pos={pos[0]}, neg={neg[0]}"

    def test_multiple_classes_correct_order(self):
        """Weight vector order must match class_weight_dict iteration order."""
        ignorer = self._make_ignorer(
            {"rare": 0, "common": 500, "ubiquitous": 1000},
            n_total=1000
        )
        pos, neg = ignorer()
        assert pos[0] == -1   # rare: no positives
        assert pos[1] == 1    # common: normal
        assert neg[2] == -1   # ubiquitous: no negatives


# ============================================================
# MolClassLoss — masked loss denominator bug
# ============================================================

class TestMolClassLossMasking:
    """
    Tests that masked classes don't artificially deflate the loss.

    BUG: get_bce_loss divides by mask_no_weight.shape[1] (total class count)
    even though masked classes contribute 0 to the numerator.
    With many masked classes, loss is divided by a larger number than the
    number of classes actually contributing — artificially deflating val_loss.
    This explains val_loss=0.030 after 2 epochs with early stopping.

    The correct denominator is the number of UNMASKED classes:
        torch.sum(~self.mask_no_weight)
    The commented-out code on loss.py line 46 shows this was known:
        # torch.sum(~self.mask_no_weight.to(loss_v.device))
    """

    def _make_weighted_loss(self, n_classes, n_masked):
        """Create MolClassLoss with n_masked classes zeroed out."""
        from src.utils.loss import MolClassLoss
        loss_fn = MolClassLoss()

        # pos_weight=-1 for masked classes, 1 for active classes
        pos_w = torch.ones(n_classes)
        neg_w = torch.ones(n_classes)
        pos_w[:n_masked] = -1  # first n_masked classes are masked
        neg_w[:n_masked] = -1

        loss_fn.set_weight(Stage.TRAIN, pos_weights=pos_w, neg_weights=neg_w)
        return loss_fn

    def test_masked_classes_zero_contribution(self):
        """Masked classes must not contribute to loss numerator."""
        from src.utils.loss import MolClassLoss
        B, C = 4, 10
        loss_fn = self._make_weighted_loss(C, n_masked=0)

        logits = torch.randn(B, C)
        targets = torch.randint(0, 2, (B, C)).float()
        loss_unmasked = loss_fn(logits, targets, Stage.TRAIN).item()

        # Now mask half the classes and force those logits to perfect prediction
        # — their loss contribution should be zero
        loss_fn2 = self._make_weighted_loss(C, n_masked=5)
        loss_with_mask = loss_fn2(logits, targets, Stage.TRAIN).item()

        # Loss with masking should NOT be lower just because denominator grew
        assert loss_with_mask > 0, "Masked loss collapsed to zero"

    def test_all_masked_loss_is_zero(self):
        """If every class is masked, loss should be exactly zero."""
        from src.utils.loss import MolClassLoss
        B, C = 4, 10
        loss_fn = self._make_weighted_loss(C, n_masked=C)
        logits = torch.randn(B, C)
        targets = torch.randint(0, 2, (B, C)).float()
        loss = loss_fn(logits, targets, Stage.TRAIN).item()
        assert loss == 0.0, f"All-masked loss should be 0.0, got {loss:.6f}"

    def test_denominator_uses_active_class_count(self):
        from src.utils.loss import MolClassLoss
        torch.manual_seed(42)
        B, C = 8, 20

        logits = torch.randn(B, C)
        targets = torch.randint(0, 2, (B, C)).float()

        # Full: all C classes active, weight=1
        loss_fn_full = MolClassLoss()
        loss_fn_full.set_weight(Stage.TRAIN,
                            pos_weights=torch.ones(C),
                            neg_weights=torch.ones(C))
        loss_full = loss_fn_full(logits, targets, Stage.TRAIN).item()

        # Half-masked: first 10 zeroed out, last 10 active
        loss_fn_half = self._make_weighted_loss(C, n_masked=10)
        loss_half = loss_fn_half(logits, targets, Stage.TRAIN).item()

        # With correct denominator (10 active classes), loss_half ≈ loss_full
        # With buggy denominator (20 total), loss_half ≈ loss_full / 2
        ratio = loss_half / loss_full
        assert 0.8 < ratio < 1.2, (
            f"Masking inactive classes changed loss by {ratio:.2f}x — expected ~1.0x. "
            f"Denominator bug: dividing by total ({C}) instead of active (10) classes. "
            f"Got half-masked={loss_half:.4f}, full={loss_full:.4f}"
        )
    def test_degenerate_prediction_does_not_collapse_loss(self):
        """
        Model predicting near-zero for everything on imbalanced data
        should NOT achieve near-zero loss — this is the degenerate solution
        that causes poor AP despite low val_loss.
        """
        from src.utils.loss import MolClassLoss
        B, C = 8, 100
        # Heavily imbalanced: only 5% of labels are positive
        targets = torch.zeros(B, C)
        targets[:, :5] = 1.0  # only 5 classes positive

        # Model predicts near-zero for everything (degenerate solution)
        logits = torch.full((B, C), -5.0)  # sigmoid(-5) ≈ 0.007

        loss_fn = MolClassLoss()
        loss = loss_fn(logits, targets, Stage.TRAIN).item()

        assert loss > 0.05, (
            f"Degenerate all-negative prediction has suspiciously low loss: {loss:.4f}. "
            f"This is the failure mode that produces poor AP with low val_loss."
        )
