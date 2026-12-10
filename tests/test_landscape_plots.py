from pathlib import Path
import ast
import importlib
import json
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from environments.landscapes_2d.env_2 import landscapes as env2
from environments.landscapes_2d.env_3 import landscapes as env3
from environments.landscapes_2d.env_4 import landscapes as env4
from environments.landscapes_2d.env_5 import landscapes as env5


CASES = [
    (env2, env2.plot_double_well, env2.double_well_high_energy_barrier,
     env2.double_well_high_energy_gradient, (2.0,), (2, 1, 0)),
    (env3, env3.plot_double_well, env3.asymmetric_double_well,
     env3.asymmetric_double_well_gradient, (1.0, 0.3), (2, 1, 0)),
    (env4, env4.plot_quadruple_well, env4.quadruple_well,
     env4.quadruple_well_gradient, (), (4, 4, 1)),
    (env5, env5.plot_quadruple_well, env5.unequal_barrier_four_well,
     env5.unequal_barrier_four_well_gradient, (0.3,), (4, 4, 1)),
]


class LandscapePlotTest(unittest.TestCase):
    def test_dynamics_and_archive(self):
        for module, _, _, gradient, args, _ in CASES:
            dynamics = importlib.import_module(module.__package__ + '.dynamics')
            with self.subTest(environment=module.__package__):
                point = np.array([0.7, 0.4])
                step = dynamics.gen_traj(*point, mobility=1, dt=0.0005,
                                         temperature=0, n_steps=1, seed=42)
                np.testing.assert_allclose(step[1], point - 0.0005 * gradient(point, *args))
                settings = dict(mobility=1, dt=0.0005, temperature=0.2, n_steps=1000, seed=42)
                trajectory = dynamics.gen_traj(*point, **settings)
                np.testing.assert_array_equal(trajectory, dynamics.gen_traj(*point, **settings))
                self.assertEqual(trajectory.shape, (1001, 2))
                self.assertTrue(np.isfinite(trajectory).all())
                self.assertTrue(((trajectory >= -2) & (trajectory <= 2)).all())
                counts, positions = dynamics.count_visits(trajectory)
                self.assertEqual(counts.sum(), len(trajectory))
                cells = np.array([dynamics.position_to_cell(p) for p in trajectory])
                for row, col in np.argwhere(counts > 0):
                    first = np.flatnonzero((cells == [row, col]).all(axis=1))[0]
                    np.testing.assert_array_equal(positions[row, col], trajectory[first])
                with tempfile.TemporaryDirectory() as directory, patch.object(plt, 'show'):
                    fake_source = Path(directory) / 'environment' / 'dynamics.py'
                    with patch.object(dynamics, '__file__', str(fake_source)):
                        dynamics.plot_trajectory(trajectory)
                    self.assertTrue((fake_source.parent / 'figs' / 'langevin_trajectory_orig.png').is_file())
                    explicit_path = Path(directory) / 'custom' / 'trajectory.png'
                    dynamics.plot_trajectory(trajectory, filename=explicit_path)
                    self.assertTrue(explicit_path.is_file())

    def test_notebooks_use_their_own_environment(self):
        for module, *_ in CASES:
            with self.subTest(environment=module.__package__):
                notebook_path = Path(module.__file__).with_name('sampling baselines.ipynb')
                notebook = json.loads(notebook_path.read_text())
                for cell in notebook['cells']:
                    if cell['cell_type'] == 'code':
                        compile(''.join(cell['source']), str(notebook_path), 'exec')
                # Execute imports without creating the notebook's output directory.
                imports = ast.parse(''.join(notebook['cells'][0]['source']))
                imports.body = [node for node in imports.body if isinstance(node, (ast.Import, ast.ImportFrom))]
                namespace = {}
                exec(compile(imports, str(notebook_path), 'exec'), namespace)
                self.assertEqual(namespace['dynamics'].__package__, module.__package__)
                self.assertEqual(namespace['gen_traj'].__module__, module.__package__ + '.dynamics')
                self.assertEqual(namespace['plot_trajectory'].__module__, module.__package__ + '.dynamics')

    def test_gradients_and_grid_shapes(self):
        for module, _, energy, gradient, args, _ in CASES:
            with self.subTest(environment=module.__name__):
                for point in (np.array([0.7, 0.4]), np.array([-1.2, -0.8])):
                    offsets = np.eye(2)*1e-6
                    numerical = [(energy(point+d, *args)-energy(point-d, *args))/2e-6 for d in offsets]
                    np.testing.assert_allclose(gradient(point, *args), numerical, rtol=1e-6, atol=1e-8)
                grid = np.meshgrid(np.linspace(-2, 2, 10), np.linspace(-2, 2, 10))
                self.assertEqual(energy(grid, *args).shape, (10, 10))
                self.assertEqual(gradient(grid, *args).shape, (2, 10, 10))

    def test_plotted_critical_points_and_output_paths(self):
        for module, plot, energy, gradient, args, expected_counts in CASES:
            with self.subTest(environment=module.__name__), tempfile.TemporaryDirectory() as directory:
                fake_source = Path(directory)/'environment'/'landscapes.py'
                with patch.object(module, '__file__', str(fake_source)), \
                        patch.object(plt, 'show'), patch.object(plt, 'close'):
                    plot()
                    fig = plt.gcf()
                try:
                    self.assertEqual(len(list((fake_source.parent/'figs').glob('*.png'))), 1)
                    observed = [0, 0, 0]
                    for collection in fig.axes[0].collections:
                        label = collection.get_label()
                        kind = next((i for i, prefix in enumerate(('Minima', 'Saddle', 'Local maximum'))
                                     if label.startswith(prefix)), None)
                        if kind is None:
                            continue
                        for point in np.asarray(collection.get_offsets()):
                            observed[kind] += 1
                            np.testing.assert_allclose(gradient(point, *args), 0, atol=1e-10)
                            offsets = np.eye(2)*1e-5
                            hessian = np.column_stack([(gradient(point+d, *args)-gradient(point-d, *args))/2e-5
                                                       for d in offsets])
                            eigenvalues = np.linalg.eigvalsh(hessian)
                            self.assertEqual(int((eigenvalues > 0).sum()), (2, 1, 0)[kind])
                    self.assertEqual(tuple(observed), expected_counts)
                finally:
                    plt.close(fig)


if __name__ == '__main__':
    unittest.main()
