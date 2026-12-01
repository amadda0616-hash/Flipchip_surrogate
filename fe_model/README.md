# FE model inputs

Files behind the FE dataset described in the main [README](../README.md). The Workbench project itself is not included (size, and it was built with an Ansys Academic Student license).

| File | What it is |
|---|---|
| `materials_flipchip.xml` | Engineering Data export of the six materials: silicon die, underfill (Prony series), BT/ABF substrate (orthotropic), indium TIM (generalized Garofalo creep), copper lid, epoxy adhesive (temperature-dependent E and α). |
| `apdl_heat_generation.mac` | APDL command snippets for load steps 2 and 3: temperature-indexed volumetric heat generation in the die (2.745 → 1.35 → 0.5 W/mm³ at ≤ 95 / 100 / 105 °C), then switched off. Copied unchanged from the solver input. |
| `Master_DOE_1200.csv` | The 1,200 design points (P1–P6 thicknesses in mm). |
| `ansys_batch_runner.py` | Python driver that ran the DOE through Workbench in batches of 50, with per-point error logging and a one-hour watchdog for frozen solves. Cleaned copy: paths and start row turned into arguments; the per-point Workbench steps are unchanged. `--out` must match the folder the APDL post-processing writes to. |
| `screenshots/` | Mesh and outline tree, named selections used as virtual sensors, initial temperature (120 °C), the Workbench heat-generation load that the APDL table overrides in step 2. |

Key solver settings, read from the solver input of one design point (the setup is the same for every point; mesh size varies with geometry):

- PLANE293 (thermal) / PLANE183 (structural), 1 mm thickness (KEYOPT(3) = 3; plane stress in the structural run). 4,769 nodes and 1,471 elements for that design.
- Structural run: transient with HHT time integration, NLGEOM on, creep off in step 1 and on in steps 2–3.
- Bodies share nodes at the interfaces (perfect bonding, no contact elements).
- Strain-free reference 120 °C for substrate, underfill, die, TIM and adhesive. The copper lid has no material reference and uses the global 22 °C. This is a setup error; see Section 7.1 of the main README.
- Convection to 22 °C with h = 2,000 W/m²K and 5 W/m²K. NLGEOM on in the structural run.
