# BXDE in MIFUNE

BXDE is an energy-space rare-event sampler for isolated systems. It wraps an
existing MIFUNE Cartesian propagator; it adds no Langevin friction or second
integrator. When potential energy reaches the active box boundary, velocities
are reflected. After a declared number of upper-bound hits, the next energy
window is promoted.

The controller state must be stored with the MIFUNE checkpoint. BXDE output is
only a sampling trajectory: ORACLE identifies persistent bond-order/topology
events and LINK certifies proposed elementary steps.
