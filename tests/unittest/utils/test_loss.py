import pytest

from src.utils.loss import HingeRankLoss
import torch
import numpy as np
import random

from torch.testing import assert_close

class TestHingeRankLoss:

    def test_loss_calc(self):

        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=3, num_neg=3, alpha=0.5)

        pred = torch.tensor([
            [0.1, 0.3, 0.5],
            [0.2, 0.6, 0.7],
            [0.3, 0.1, 0.9]
        ])
        gt = torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0]
        ])
        mol_class_i = torch.tensor([0,1,2])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        np.testing.assert_allclose(torch.mean(loss_v).item(), 0.325)

    def test_loss_calc_hard(self):
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=1, num_neg=1, alpha=0.5)

        pred = torch.tensor([
            [0.1, 0.3, 0.5],
            [0.2, 0.6, 0.7],
            [0.3, 0.1, 0.9]
        ])
        gt = torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0]
        ])
        mol_class_i = torch.tensor([0,1,2])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        assert torch.mean(loss_v).item() == 0.5

    def test_loss_aux_slack(self):

        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=3, num_neg=3, alpha=0.1)

        pred = torch.tensor([
            [0.1, 0.1, 0.74],
            [0.2, 0.6, 0.85],
            [0.3, 0.3, 0.9]
        ])
        gt = torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0]
        ])
        # random positives None, [0, 1], [1]

        mol_class_i = torch.tensor([0,1,2])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        true_is_pair_with_slack = torch.tensor([
            [
                [False, False, False],
                [False, False, False],
                [False, False, False]
            ],
            [
                [True, False, False],
                [False, False, False],
                [False, False, False]
            ],
            [
                [True, False, False],
                [False, False, False],
                [False, False, False]
            ]
        ])

        #print(aux_data['is_pair_with_slack'])

        assert_close(aux_data['is_pair_with_slack'], true_is_pair_with_slack)

    def test_loss_aux_pairs(self):

        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=3, num_neg=3, alpha=0.1)

        pred = torch.tensor([
            [0.1, 0.1, 0.74],
            [0.2, 0.6, 0.85],
            [0.3, 0.3, 0.9]
        ])
        gt = torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0]
        ])
        mol_class_i = torch.tensor([0,1,2])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        true_is_pair = torch.tensor([
            [
                [False, False, False],
                [False, False, False],
                [False, False, False]
            ],
            [
                [True, False, False],
                [True, False, False],
                [False, False, False]
            ],
            [
                [True, True, False],
                [False, False, False],
                [False, False, False]
            ]
        ])

        assert_close(aux_data['is_pair'], true_is_pair)

    def test_loss_aux_delta(self):

        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=3, num_neg=3, alpha=0.1)

        pred = torch.tensor([
            [0.1, 0.1, 0.74],
            [0.2, 0.6, 0.85],
            [0.3, 0.3, 0.9]
        ])
        gt = torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0]
        ])
        mol_class_i = torch.tensor([0,1,2])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        delta_per_pair = torch.tensor([
            [
                [float('-inf'), float('-inf'), float('-inf')],
                [float('-inf'), float('-inf'), float('-inf')],
                [float('-inf'), float('-inf'), float('-inf')]
            ],
            [
                [-0.2, float('-inf'), float('-inf')],
                [0.3, float('-inf'), float('-inf')],
                [float('-inf'), float('-inf'), float('-inf')]
            ],
            [
                [-0.05, 0.11, float('-inf')],
                [float('-inf'), float('-inf'), float('-inf')],
                [float('-inf'), float('-inf'), float('-inf')]
            ]
        ])

        assert_close(aux_data['delta_per_pair'], delta_per_pair)

    def test_calc_metrics(self):
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=5, num_neg=5, alpha=0.1)

        # positives: None, [4, 0, 1], [1,3], [4,2,0], [2]

        pred = torch.tensor([
            [0.3,  0.6,  0.9, 0.5, 0.1],
            [0.5,  0.7,  0.5, 0.9, 0.5],
            [0.2,  0.9,  0.8, 0.6, 0.5],
            [0.7, 0.55,  0.3, 0.1, 0.2],
            [0.9,  0.8, 0.49, 0.7, 0.9]
        ])
        gt = torch.tensor([
            [1, 1, 0, 1, 0],
            [1, 1, 1, 0, 0],
            [1, 0, 0, 1, 1],
            [1, 0, 1, 0, 0],
            [1, 1, 0, 1, 0]
        ])
        mol_class_i = torch.tensor([0,1,2,3,4])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        batch_class_counts = torch.tensor([5, 9, 2, 1, 3])

        metrics = loss.calc_metrics(aux_data, batch_class_counts, 2, 2)

        true_avg_slack = torch.tensor([2/3, 1, 1/2, 1/2])
        assert_close(metrics['avg_slack'], true_avg_slack)
        true_total_slack = torch.tensor([4, 6, 3, 2])
        assert_close(metrics['total_slack'], true_total_slack)
        true_total_pair = torch.tensor([6, 6, 6, 4])
        assert_close(metrics['total_pair'], true_total_pair)
        true_avg_pos = torch.FloatTensor([3, 2, 3, 1])
        assert_close(metrics['avg_pos'], true_avg_pos)
        true_avg_neg = torch.FloatTensor([2, 3, 2, 4])
        assert_close(metrics['avg_neg'], true_avg_neg)
        true_delta = torch.tensor([-0.1, 0.25, -0.3, 0.05, -0.2, 0.15, -0.4, -0.3, 0.01, -0.6, -0.5, -0.19, -0.2, 0.6, -0.3, 0.5, -0.4, 0.4, -0.4, 0, 0.3, 0.4])
        assert_close(metrics['delta'], true_delta)
        true_avg_delta = torch.tensor([-0.025, -0.33, 0.1, 0.075])
        assert_close(metrics['avg_delta'], true_avg_delta)

        true_avg_slack_topK = torch.tensor([2/3, 1/2])
        assert_close(metrics['avg_slack_topK'], true_avg_slack_topK)
        true_total_slack_topK = torch.tensor([4, 2])
        assert_close(metrics['total_slack_topK'], true_total_slack_topK)
        true_total_pair_topK = torch.tensor([6, 4])
        assert_close(metrics['total_pair_topK'], true_total_pair_topK)

        true_avg_slack_bottomK = torch.tensor([1/2, 1])
        assert_close(metrics['avg_slack_bottomK'], true_avg_slack_bottomK)
        true_total_slack_bottomK = torch.tensor([3, 6])
        assert_close(metrics['total_slack_bottomK'], true_total_slack_bottomK)
        true_total_pair_bottomK = torch.tensor([6, 6])
        assert_close(metrics['total_pair_bottomK'], true_total_pair_bottomK)

    def test_loss_repeat_class(self):

        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

        loss = HingeRankLoss(num_pos=5, num_neg=5, alpha=0.1)

        # positives: None, [0,1], [1], [2, 0], [2]

        pred = torch.tensor([
            [0.3,  0.6,  0.9, 0.5, 0.1],
            [0.5,  0.7,  0.5, 0.9, 0.5],
            [0.2,  0.9,  0.8, 0.6, 0.5],
        ])
        gt = torch.tensor([
            [1, 1, 0, 1, 0],
            [1, 1, 1, 0, 0],
            [1, 0, 0, 1, 1],
        ])
        mol_class_i = torch.tensor([0, 1, 2, 3, 4])

        loss_v, aux_data = loss(pred, gt, mol_class_i)

        
        np.testing.assert_allclose(loss_v, torch.tensor([0.35, 0.45, 0.45, 0.05]))

if __name__ == "__main__":
    pytest.main()
