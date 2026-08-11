"""Unit tests for toy model experiments.

Tests cover:
- Model architecture and forward pass
- Data generation
- Training and evaluation
- Metrics computation
- CLI argument parsing
"""

import pytest
import numpy as np
import torch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# Test fixtures
# ============================================================================

@pytest.fixture
def model_params():
    """Default parameters for model creation."""
    return {
        'n_features': 20,
        'm_dims': 10,
        'n_tasks': 3,
        'n_heads_per_task': 1,
        'phi_depth': 2,
        'phi_nonlinear': False,
        'study_layer': 1,
    }


@pytest.fixture
def small_model_params():
    """Smaller parameters for faster tests."""
    return {
        'n_features': 8,
        'm_dims': 4,
        'n_tasks': 2,
        'n_heads_per_task': 1,
        'phi_depth': 1,
        'phi_nonlinear': False,
        'study_layer': 1,
    }


@pytest.fixture
def set_seed():
    """Set random seeds for reproducibility."""
    np.random.seed(42)
    torch.manual_seed(42)


# ============================================================================
# Test Model
# ============================================================================

class TestFeatureReaderModel:
    """Tests for the FeatureReaderModel."""
    
    def test_model_initialization(self, model_params):
        """Test model initializes with correct architecture."""
        from toy_experiments.model import FeatureReaderModel
        
        model = FeatureReaderModel(**model_params)
        
        assert model.n_features == model_params['n_features']
        assert model.m_dims == model_params['m_dims']
        assert model.n_tasks == model_params['n_tasks']
        assert len(model.heads) == model_params['n_tasks']
    
    def test_model_forward_pass(self, model_params, set_seed):
        """Test forward pass produces correct output shapes."""
        from toy_experiments.model import FeatureReaderModel
        
        model = FeatureReaderModel(**model_params)
        batch_size = 16
        x = torch.randn(batch_size, model_params['n_features'])
        
        for task_id in range(model_params['n_tasks']):
            output, activations = model(x, task_id)
            
            # Check activations shape
            assert activations.shape == (batch_size, model_params['m_dims'])
            # Check output shape (squeezed for single head)
            assert output.shape == (batch_size,)
    
    def test_model_forward_multihead(self, set_seed):
        """Test forward pass with multiple heads per task."""
        from toy_experiments.model import FeatureReaderModel
        
        model = FeatureReaderModel(
            n_features=10, m_dims=5, n_tasks=2, n_heads_per_task=3,
            phi_depth=1, phi_nonlinear=False, study_layer=1
        )
        batch_size = 8
        x = torch.randn(batch_size, 10)
        
        output, activations = model(x, task_id=0)
        assert activations.shape == (batch_size, 5)
        assert output.shape == (batch_size, 3)
    
    def test_get_encoder_matrix(self, small_model_params, set_seed):
        """Test encoder matrix extraction."""
        from toy_experiments.model import FeatureReaderModel
        
        model = FeatureReaderModel(**small_model_params)
        phi = model.get_encoder_matrix()
        
        # Shape should be (m_dims, n_features)
        assert phi.shape == (small_model_params['m_dims'], small_model_params['n_features'])
        assert isinstance(phi, np.ndarray)
    
    def test_get_head_weights(self, small_model_params, set_seed):
        """Test head weight extraction."""
        from toy_experiments.model import FeatureReaderModel
        
        model = FeatureReaderModel(**small_model_params)
        
        for task_id in range(small_model_params['n_tasks']):
            weights = model.get_head_weights(task_id)
            assert weights.shape == (small_model_params['n_heads_per_task'], small_model_params['m_dims'])
    
    def test_encoder_depth(self, set_seed):
        """Test encoder with different depths."""
        from toy_experiments.model import FeatureReaderModel
        
        for depth in [1, 2, 3]:
            model = FeatureReaderModel(
                n_features=10, m_dims=5, n_tasks=2, n_heads_per_task=1,
                phi_depth=depth, phi_nonlinear=False, study_layer=1
            )
            # Count linear layers in encoder
            linear_count = sum(1 for m in model.encoder if isinstance(m, torch.nn.Linear))
            assert linear_count == depth
    
    def test_encoder_nonlinearity(self, set_seed):
        """Test encoder with and without nonlinearity."""
        from toy_experiments.model import FeatureReaderModel
        
        # Without nonlinearity
        model_linear = FeatureReaderModel(
            n_features=10, m_dims=5, n_tasks=2, n_heads_per_task=1,
            phi_depth=2, phi_nonlinear=False, study_layer=1
        )
        relu_count_linear = sum(1 for m in model_linear.encoder if isinstance(m, torch.nn.ReLU))
        assert relu_count_linear == 0
        
        # With nonlinearity
        model_nonlinear = FeatureReaderModel(
            n_features=10, m_dims=5, n_tasks=2, n_heads_per_task=1,
            phi_depth=2, phi_nonlinear=True, study_layer=1
        )
        relu_count_nonlinear = sum(1 for m in model_nonlinear.encoder if isinstance(m, torch.nn.ReLU))
        assert relu_count_nonlinear == 1  # ReLU after first layer, not last


# ============================================================================
# Test Data Generation
# ============================================================================

class TestDataGeneration:
    """Tests for data generation functions."""
    
    def test_generate_task_data_shapes(self, set_seed):
        """Test generated data has correct shapes."""
        from toy_experiments.data import generate_task_data
        
        n_features = 10
        n_samples = 100
        task_beta = np.random.randn(n_features)
        activation_pattern = [0, 1, 2, 3, 4]
        
        F, y, _ = generate_task_data(n_features, n_samples, task_beta, activation_pattern)
        
        assert F.shape == (n_samples, n_features)
        assert y.shape[0] == n_samples
    
    def test_generate_task_data_multihead(self, set_seed):
        """Test data generation with multiple heads."""
        from toy_experiments.data import generate_task_data
        
        n_features = 10
        n_samples = 100
        n_heads = 3
        task_beta = np.random.randn(n_features, n_heads)
        activation_pattern = list(range(n_features))
        
        F, y, _ = generate_task_data(n_features, n_samples, task_beta, activation_pattern)
        
        assert F.shape == (n_samples, n_features)
        assert y.shape == (n_samples, n_heads)
    
    def test_generate_task_data_sparsity(self, set_seed):
        """Test that sparsity is applied correctly."""
        from toy_experiments.data import generate_task_data
        
        n_features = 20
        n_samples = 1000
        task_beta = np.random.randn(n_features)
        activation_pattern = [0, 1, 2]  # Only first 3 features active
        
        F, y, _ = generate_task_data(
            n_features, n_samples, task_beta, activation_pattern,
            activation_sparsity=0.9
        )
        
        # Features outside activation pattern should be all zeros
        assert np.allclose(F[:, 3:], 0)
    
    def test_create_task_beta(self, set_seed):
        """Test task beta creation."""
        from toy_experiments.data import create_task_beta
        
        total_features = 20
        n_heads = 2
        all_betas = np.random.randn(total_features, n_heads)
        task_features = [0, 1, 2, 3]
        
        # Different importance
        beta_diff = create_task_beta(task_features, all_betas, total_features, 0.0)
        assert beta_diff.shape == (total_features, n_heads)
        # Non-task features should be antialigned, so check they are negative of originals
        np.testing.assert_allclose(beta_diff[4:, :], -all_betas[4:, :])
        assert not np.allclose(beta_diff[:4, :], 0)  # Task features should be non-zero
        
        # Shared importance
        beta_shared = create_task_beta(task_features, all_betas, total_features, 1.0)
        np.testing.assert_array_equal(beta_shared, all_betas)


# ============================================================================
# Test Training
# ============================================================================

class TestTraining:
    """Tests for training functions."""
    
    def test_train_model(self, small_model_params, set_seed):
        """Test training reduces loss."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import train_model
        from toy_experiments.data import generate_task_data
        
        model = FeatureReaderModel(**small_model_params)
        
        # Generate simple data
        n_samples = 200
        task_beta = np.random.randn(small_model_params['n_features'])
        activation_pattern = list(range(small_model_params['n_features']))
        F, y, _ = generate_task_data(
            small_model_params['n_features'], n_samples, task_beta, 
            activation_pattern, activation_sparsity=0.5
        )
        
        losses = train_model(
            model, F, y, task_ids=0, n_epochs=50, lr=0.01
        )
        
        assert len(losses) == 50
        assert losses[-1] < losses[0]  # Loss should decrease
    
    def test_evaluate_model(self, small_model_params, set_seed):
        """Test model evaluation."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import evaluate_model
        
        model = FeatureReaderModel(**small_model_params)
        
        n_samples = 100
        F = np.random.randn(n_samples, small_model_params['n_features'])
        y = np.random.randn(n_samples, 1)
        
        loss = evaluate_model(model, F, y, task_id=0)
        
        assert isinstance(loss, float)
        assert loss >= 0
    
    def test_train_encoder_only(self, small_model_params, set_seed):
        """Test training only the encoder."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import train_model
        
        model = FeatureReaderModel(**small_model_params)
        
        # Store initial head weights
        initial_head_weights = model.get_head_weights(0).copy()
        
        n_samples = 100
        F = np.random.randn(n_samples, small_model_params['n_features'])
        y = np.random.randn(n_samples, 1)
        
        train_model(
            model, F, y, task_ids=0, n_epochs=10,
            train_encoder=True, train_heads=False
        )
        
        # Head weights should not change
        final_head_weights = model.get_head_weights(0)
        np.testing.assert_array_equal(initial_head_weights, final_head_weights)
    
    def test_train_head_only(self, small_model_params, set_seed):
        """Test training only the head."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import train_model
        
        model = FeatureReaderModel(**small_model_params)
        
        # Store initial encoder matrix
        initial_phi = model.get_encoder_matrix().copy()
        
        n_samples = 100
        F = np.random.randn(n_samples, small_model_params['n_features'])
        y = np.random.randn(n_samples, 1)
        
        train_model(
            model, F, y, task_ids=0, n_epochs=10,
            train_encoder=False, train_heads=True
        )
        
        # Encoder should not change
        final_phi = model.get_encoder_matrix()
        np.testing.assert_array_almost_equal(initial_phi, final_phi)


# ============================================================================
# Test Metrics
# ============================================================================

class TestMetrics:
    """Tests for metric computation functions."""
    
    def test_compute_capacity(self, set_seed):
        """Test capacity computation."""
        from toy_experiments.metrics import compute_capacity
        
        # Create a simple Phi matrix
        Phi = np.random.randn(5, 10)
        
        C, G = compute_capacity(Phi)
        
        assert C.shape == (10,)
        assert G.shape == (10, 10)
        assert np.all(C >= 0)
        assert np.all(C <= 1)
    
    def test_compute_capacity_orthogonal(self, set_seed):
        """Test capacity is 1 for orthogonal features."""
        from toy_experiments.metrics import compute_capacity
        
        # Create orthogonal Phi matrix
        Phi = np.eye(5, 5)
        
        C, G = compute_capacity(Phi)
        
        np.testing.assert_array_almost_equal(C, np.ones(5))
    
    def test_compute_capacity_norm(self, set_seed):
        """Test normalized capacity computation."""
        from toy_experiments.metrics import compute_capacity_norm
        
        Phi = np.random.randn(5, 10)
        C_norm = compute_capacity_norm(Phi)
        
        assert C_norm.shape == (10,)
        assert np.all(C_norm > 0)
    
    def test_compute_importance_metrics(self, set_seed):
        """Test importance metrics computation."""
        from toy_experiments.metrics import compute_importance_metrics
        
        Phi = np.random.randn(5, 10)
        betas = np.random.randn(10)
        w = np.random.randn(5)
        
        I = compute_importance_metrics(Phi, betas, w)
        
        assert I.shape == (10,)
    
    def test_compute_capacities_evolution_filtered(self, set_seed):
        """Test capacity evolution computation."""
        from toy_experiments.metrics import compute_capacities_evolution_filtered
        
        # Create phi snapshots
        phi_snapshots = [np.random.randn(5, 10) for _ in range(3)]
        feature_assignments = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
        
        result = compute_capacities_evolution_filtered(phi_snapshots, feature_assignments)
        
        assert len(result) == 3  # 3 tasks
        for task_idx in range(3):
            assert len(result[task_idx]) == 3  # 3 snapshots


# ============================================================================
# Test CLI
# ============================================================================

class TestCLI:
    """Tests for command-line interface."""
    
    def test_parse_args_defaults(self):
        """Test default argument values."""
        from toy_experiments.cli import parse_args
        import sys
        
        # Backup sys.argv
        original_argv = sys.argv
        sys.argv = ['test']
        
        try:
            args = parse_args()
            
            assert args.m_dims == 20
            assert args.n_tasks == 5
            assert args.total_features == 80
            assert args.overlap == 0.4
            assert args.importance == 1.0
        finally:
            sys.argv = original_argv
    
    def test_build_experiment_name(self):
        """Test experiment name generation."""
        from toy_experiments.cli import build_experiment_name
        import argparse
        
        args = argparse.Namespace(
            overlap=0.4,
            importance=1.0,
            m_dims=20,
            n_tasks=5,
            total_features=80,
            n_epochs=100,
            n_samples=1000,
            n_heads=1,
            phi_depth=2,
            phi_nonlinear=False,
            study_layer=1,
            seeds=[1, 42],
            training_mode='sequential'
        )
        
        name = build_experiment_name(args)
        
        assert 'overlap=0.4' in name
        assert 'importance=1.0' in name
        assert 'm_dims=20' in name
        assert 'seeds=1-42' in name
        assert 'mode=sequential' in name


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests for end-to-end functionality."""
    
    def test_full_training_loop(self, set_seed):
        """Test a complete training loop with multiple tasks."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import train_model, evaluate_model
        from toy_experiments.data import generate_task_data
        
        n_features = 16
        m_dims = 8
        n_tasks = 2
        n_samples = 200
        
        model = FeatureReaderModel(
            n_features=n_features,
            m_dims=m_dims,
            n_tasks=n_tasks,
            n_heads_per_task=1,
            phi_depth=1,
            phi_nonlinear=False,
            study_layer=1
        )
        
        results = []
        for task_id in range(n_tasks):
            # Generate data
            task_beta = np.zeros(n_features)
            start_idx = task_id * (n_features // n_tasks)
            end_idx = (task_id + 1) * (n_features // n_tasks)
            task_beta[start_idx:end_idx] = np.random.randn(end_idx - start_idx)
            
            activation_pattern = list(range(start_idx, end_idx))
            F, y, _ = generate_task_data(
                n_features, n_samples, task_beta, activation_pattern,
                activation_sparsity=0.5
            )
            
            # Train
            losses = train_model(
                model, F, y, task_ids=task_id, n_epochs=100, lr=0.05
            )
            
            # Evaluate
            test_F, test_y, _ = generate_task_data(
                n_features, 50, task_beta, activation_pattern,
                activation_sparsity=0.5
            )
            test_loss = evaluate_model(model, test_F, test_y, task_id)
            
            results.append({
                'task_id': task_id,
                'final_train_loss': losses[-1],
                'test_loss': test_loss
            })
        
        # Verify training worked
        for r in results:
            assert r['final_train_loss'] < 1.0  # Training should reduce loss significantly


# ============================================================================
# Test Logging
# ============================================================================

class TestLogging:
    """Tests for metrics logging utilities."""
    
    def test_metrics_logger_basic(self, tmp_path):
        """Test basic MetricsLogger functionality."""
        from toy_experiments.logging import MetricsLogger
        
        logger = MetricsLogger(str(tmp_path), "test_metrics.csv")
        
        logger.log('accuracy', 0.95, training_exp=1, epoch=0)
        logger.log('loss', 0.05, training_exp=1, epoch=0)
        logger.step()
        logger.log('accuracy', 0.96, training_exp=1, epoch=1)
        
        assert logger.x_plot == 1
        
        logger.save()
        
        # Check file was created
        import os
        assert os.path.exists(os.path.join(tmp_path, "test_metrics.csv"))
        
        # Check content
        import csv
        with open(os.path.join(tmp_path, "test_metrics.csv"), 'r') as f:
            reader = csv.reader(f)
            rows = list(reader)
            assert rows[0] == ['metric_name', 'training_exp', 'epoch', 'x_plot', 'value']
            assert len(rows) == 4  # header + 3 data rows
    
    def test_metrics_logger_log_dict(self, tmp_path):
        """Test logging multiple metrics at once."""
        from toy_experiments.logging import MetricsLogger
        
        logger = MetricsLogger(str(tmp_path))
        
        metrics = {'accuracy': 0.9, 'loss': 0.1, 'capacity': 0.5}
        logger.log_dict(metrics, training_exp=1, epoch=0)
        
        logger.save()
        
        import csv
        with open(os.path.join(tmp_path, "metrics_all.csv"), 'r') as f:
            reader = csv.reader(f)
            rows = list(reader)
            assert len(rows) == 4  # header + 3 metrics
    
    def test_metric_computer(self):
        """Test MetricComputer registry."""
        from toy_experiments.logging import MetricComputer
        
        computer = MetricComputer()
        computer.register('double', lambda x: x * 2)
        computer.register('square', lambda x: x ** 2)
        
        assert computer.compute('double', x=5) == 10
        assert computer.compute('square', x=3) == 9
        
        all_metrics = computer.compute_all(x=4)
        assert all_metrics == {'double': 8, 'square': 16}
        
        subset = computer.compute_subset(['double'], x=7)
        assert subset == {'double': 14}
        
        assert set(computer.available_metrics) == {'double', 'square'}


# ============================================================================
# Test New Metric Functions
# ============================================================================

class TestNewMetrics:
    """Tests for new per-task metric functions."""
    
    def test_compute_task_capacity(self, set_seed):
        """Test per-task capacity computation."""
        from toy_experiments.metrics import compute_task_capacity
        
        Phi = np.random.randn(5, 10)
        feature_indices = [0, 1, 2]
        
        capacity = compute_task_capacity(Phi, feature_indices)
        
        assert isinstance(capacity, float)
        assert 0 <= capacity <= 1
    
    def test_compute_task_capacity_empty(self):
        """Test capacity with empty feature list."""
        from toy_experiments.metrics import compute_task_capacity
        
        Phi = np.random.randn(5, 10)
        
        capacity = compute_task_capacity(Phi, [])
        assert capacity == 0.0
    
    def test_compute_task_capacity_norm(self, set_seed):
        """Test per-task capacity norm computation."""
        from toy_experiments.metrics import compute_task_capacity_norm
        
        Phi = np.random.randn(5, 10)
        feature_indices = [0, 1, 2]
        
        capacity_norm = compute_task_capacity_norm(Phi, feature_indices)
        
        assert isinstance(capacity_norm, float)
        assert capacity_norm > 0
    
    def test_compute_task_norm(self, set_seed):
        """Test per-task feature norm computation."""
        from toy_experiments.metrics import compute_task_norm
        
        Phi = np.random.randn(5, 10)
        feature_indices = [0, 1, 2]
        
        norm = compute_task_norm(Phi, feature_indices)
        
        assert isinstance(norm, float)
        assert norm >= 0
    
    def test_compute_task_gamma(self, set_seed):
        """Test per-task gamma computation."""
        from toy_experiments.metrics import compute_task_gamma
        
        Phi = np.random.randn(5, 10)
        W = np.random.randn(2, 5)  # 2 heads
        feature_indices = [0, 1, 2]
        
        gamma = compute_task_gamma(Phi, W, feature_indices)
        
        assert isinstance(gamma, float)
        assert gamma >= 0
    
    def test_compute_feature_norms(self, set_seed):
        """Test feature norms computation."""
        from toy_experiments.metrics import compute_feature_norms
        
        Phi = np.random.randn(5, 10)
        
        norms = compute_feature_norms(Phi)
        
        assert norms.shape == (10,)
        assert np.all(norms >= 0)
    
    def test_compute_gamma(self, set_seed):
        """Test gamma computation."""
        from toy_experiments.metrics import compute_gamma
        
        Phi = np.random.randn(5, 10)
        W = np.random.randn(2, 5)
        
        gamma = compute_gamma(Phi, W)
        
        assert gamma.shape == (10, 2)


# ============================================================================
# Test Training with Logger
# ============================================================================

class TestTrainingWithLogger:
    """Tests for training with metrics logging."""
    
    def test_train_with_logger(self, small_model_params, set_seed, tmp_path):
        """Test training logs metrics correctly."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import train_model
        from toy_experiments.logging import MetricsLogger
        
        model = FeatureReaderModel(**small_model_params)
        logger = MetricsLogger(str(tmp_path), "training_metrics.csv")
        
        n_samples = 100
        F = np.random.randn(n_samples, small_model_params['n_features'])
        y = np.random.randn(n_samples, 1)
        
        # Define simple callbacks
        callbacks = {
            'test_metric': lambda: 1.0
        }
        
        losses = train_model(
            model, F, y, task_ids=0, n_epochs=10, lr=0.01,
            logger=logger, metric_callbacks=callbacks, log_interval=2
        )
        
        logger.save()
        
        assert len(losses) == 10
        
        # Check that metrics were logged
        import csv
        with open(os.path.join(tmp_path, "training_metrics.csv"), 'r') as f:
            reader = csv.reader(f)
            rows = list(reader)
            # Should have header + logged rows (every 2 epochs = 5 logging points)
            # Each point logs train_loss + test_metric = 2 metrics per log
            assert len(rows) > 1
    
    def test_evaluate_all_tasks(self, small_model_params, set_seed):
        """Test evaluating all tasks at once."""
        from toy_experiments.model import FeatureReaderModel
        from toy_experiments.training import evaluate_all_tasks
        
        model = FeatureReaderModel(**small_model_params)
        
        n_samples = 50
        tasks_data = []
        for t in range(small_model_params['n_tasks']):
            F_train = np.random.randn(n_samples, small_model_params['n_features'])
            F_test = np.random.randn(n_samples, small_model_params['n_features'])
            y_train = np.random.randn(n_samples, 1)
            y_test = np.random.randn(n_samples, 1)
            task_beta = np.random.randn(small_model_params['n_features'])
            task_features = list(range(t * 2, t * 2 + 2))
            tasks_data.append((F_train, F_test, y_train, y_test, task_beta, task_features))
        
        accuracies = evaluate_all_tasks(model, tasks_data)
        
        assert len(accuracies) == small_model_params['n_tasks']
        for task_idx, acc in accuracies.items():
            assert 0 < acc <= 1  # accuracy = 1/(1+MSE)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
