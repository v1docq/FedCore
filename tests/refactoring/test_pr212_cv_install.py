import torch

from fedcore.algorithm.low_rank.cv_grammar import CVGenotype, CVScopeGene, compile_cv_genotype
from fedcore.algorithm.low_rank.low_rank_opt import LowRankModel
from fedcore.algorithm.pruning.sparse.cv_channels import make_cifar_resnet18
from fedcore.experiments.cv_sparse_pilot import cv_menu
from fedcore.tools.registry.checkpoint_manager import CheckpointManager


def test_pilot_menu_and_dense_reference_restore_are_available(tmp_path):
    model = make_cifar_resnet18().eval().requires_grad_(False)
    facade = LowRankModel({"device": "cpu"})
    data = torch.zeros(1, 3, 32, 32)
    choice = cv_menu()["layer1.0"][0]
    space = facade.prepare_cv_grammar(model, data, alternatives={"layer1.0": (choice,)})
    workflow = compile_cv_genotype(CVGenotype((CVScopeGene("layer1.0", choice),)), space)
    assert workflow.expected_storage_bytes == space.source_storage_bytes
    manager = CheckpointManager(tmp_path, auto_cleanup=False)
    restored = manager.deserialize_from_bytes(manager.serialize_to_bytes(model))
    assert type(restored) is type(model)
    with torch.inference_mode():
        torch.testing.assert_close(restored(data), model(data), rtol=0, atol=0)
