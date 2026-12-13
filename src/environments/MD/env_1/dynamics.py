import json
from pathlib import Path
from tempfile import mkdtemp
import mdtraj as md
import numpy as np
from openmm import LangevinMiddleIntegrator, Platform, XmlSerializer
from openmm.app import AmberInpcrdFile, AmberPrmtopFile, DCDFile, HBonds, PME, PDBFile, Simulation
from openmm.unit import femtoseconds, kelvin, nanometer, picosecond

ROOT = Path(__file__).resolve().parent


def create_simulation(input_dir=None, temperature=300., friction=1., timestep_fs=2.,
                      seed=42, platform=None):

    if not np.isfinite([temperature, friction, timestep_fs]).all() or min(temperature, friction, timestep_fs) <= 0:
        raise ValueError('Temperature, friction and timestep must be finite and positive')
    input_dir = ROOT/'alainine-dipeptide' if input_dir is None else Path(input_dir)
    coordinates = AmberInpcrdFile(str(input_dir/'input.inpcrd'))
    parameters = AmberPrmtopFile(str(input_dir/'input.prmtop'),
                                periodicBoxVectors=coordinates.boxVectors)
    system = parameters.createSystem(nonbondedMethod=PME, nonbondedCutoff=1.*nanometer,
                                     constraints=HBonds, rigidWater=True)
    integrator = LangevinMiddleIntegrator(temperature*kelvin, friction/picosecond,
                                         timestep_fs*femtoseconds)
    integrator.setRandomNumberSeed(seed)
    options = {} if platform is None else {'platform': Platform.getPlatformByName(platform)}
    simulation = Simulation(parameters.topology, system, integrator, **options)
    simulation.context.setPositions(coordinates.positions)
    return simulation


def prepare_simulation(simulation, equilibration_steps=10_000, velocity_seed=42):
    if type(equilibration_steps) is not int or equilibration_steps < 0:
        raise ValueError('equilibration_steps must be a nonnegative integer')
    simulation.minimizeEnergy()
    simulation.context.setVelocitiesToTemperature(simulation.integrator.getTemperature(), velocity_seed)
    simulation.step(equilibration_steps)
    return simulation.context.getState(positions=True, velocities=True, parameters=True,
                                       integratorParameters=True)


def simulate_segment(simulation, restart_state=None, n_steps=10_000, record_interval=500,
                     output_root=None):

    output_root = ROOT/'md_runs' if output_root is None else Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='segment_', dir=output_root)).resolve()
    (directory/'states').mkdir()
    start = simulation.context.getState(positions=True)
    start_step = simulation.currentStep
    simulation.saveState(str(directory/'start_state.xml'))
    with (directory/'start.pdb').open('w') as handle:
        PDBFile.writeFile(simulation.topology, start.getPositions(), handle)

    metadata = dict(n_steps=n_steps, record_interval=record_interval, start_step=start_step,
        timestep_fs=simulation.integrator.getStepSize().value_in_unit(femtoseconds),
        temperature_K=simulation.integrator.getTemperature().value_in_unit(kelvin),
        friction_per_ps=simulation.integrator.getFriction().value_in_unit(picosecond**-1),
        integrator_seed=simulation.integrator.getRandomNumberSeed(),
        platform=simulation.context.getPlatform().getName(),
        restart_protocol='Retain velocities; XML does not restore RNG state', frames=[])
    (directory/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    # Store the physical model as well as states for future reconstruction.
    (directory/'system.xml').write_text(XmlSerializer.serialize(simulation.system))
    (directory/'integrator.xml').write_text(XmlSerializer.serialize(simulation.integrator))
    with (directory/'trajectory.dcd').open('wb') as handle:
        writer = DCDFile(handle, simulation.topology, simulation.integrator.getStepSize(),
                         firstStep=start_step+record_interval, interval=record_interval)
        for frame in range(n_steps//record_interval):
            simulation.step(record_interval)
            state = simulation.context.getState(positions=True, velocities=True, parameters=True,
                                                 integratorParameters=True)
            writer.writeModel(state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors())
            filename = f'states/frame_{frame:05d}.xml'
            (directory/filename).write_text(XmlSerializer.serialize(state))
            metadata['frames'].append(dict(frame=frame, step=simulation.currentStep,
                time_ps=state.getTime().value_in_unit(picosecond), state_file=filename))
    simulation.saveState(str(directory/'final_state.xml'))
    (directory/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (directory/'COMPLETE').write_text('Segment and matching restart states saved.\n')
    return directory


def load_phi_psi(directory):

    directory = Path(directory)
    trajectory = md.load(str(directory/'trajectory.dcd'), top=str(directory/'start.pdb'))
    _, phi = md.compute_phi(trajectory)
    _, psi = md.compute_psi(trajectory)
    if phi.shape[1] != 1 or psi.shape[1] != 1:
        raise ValueError('Expected one phi/psi pair for capped alanine dipeptide')
    return trajectory, np.degrees(np.column_stack((phi[:, 0], psi[:, 0])))


def plot_visit_heatmap(visit_counts, filename=None):
    import matplotlib.pyplot as plt

    counts = np.asarray(visit_counts)
    if counts.ndim != 2 or counts.size == 0 or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError('visit_counts must be a nonempty, finite, nonnegative 2D array')
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    heatmap = ax.imshow(counts, origin='lower', extent=(-180, 180, -180, 180),
                        cmap='coolwarm', vmin=0, vmax=max(1, counts.max()), interpolation='nearest')
    fig.colorbar(heatmap, ax=ax, label='Recorded frames per cell')
    ax.set(xlabel='φ (degrees)', ylabel='ψ (degrees)',
           title='Alanine dipeptide visitation — periodic boundaries', aspect='equal')
    ax.set_xticks(np.linspace(-180, 180, counts.shape[1]+1))
    ax.set_yticks(np.linspace(-180, 180, counts.shape[0]+1))
    ax.grid(color='black', linewidth=.4, alpha=.3)
    if filename is not None:
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filename, dpi=200)
    return fig, ax
