.. _differentiable:

=========================
Differentiable retrievals
=========================

TauREx 4 adds a differentiable implementation of the transmission forward
model in ``taurex.differentiability``. It mirrors the numpy pipeline but
expresses every stage as ``jax.numpy`` operations, so one ``jax.grad`` returns
the gradient of the spectrum with respect to all fitting parameters and
``jax.jit`` compiles the forward pass into a single program.

The taurex objects remain the source of truth. Profiles, gases, contributions,
priors, bounds, and opacity tables come from the same object graph the input
file builds; only the arithmetic is re-expressed in JAX. A fit therefore uses
the same parameter file, priors, bounds, and HDF5 output as a nested-sampling
run.

Installation
------------

The differentiable backend is installed with TauREx. JAX, ``numpyro``,
``optax``, and ``blackjax`` are main dependencies.

How the fit works
-----------------

1. The posterior is maximised over an unconstrained vector ``u`` that is mapped
   onto the fitting parameters through their own priors, so the bounds and
   priors in the input file hold by construction.
2. ``optax.lbfgs`` drives the model to the posterior mode. The L-BFGS step is
   used instead of ``jax.scipy.optimize.minimize`` because a retrieval
   objective easily violates a strict Wolfe line search, and optax keeps the
   best step it found rather than aborting the fit.
3. ``jax.hessian`` at the mode gives the Laplace covariance. Directions the
   data leave unconstrained are recognised and whitened with the prior
   variance, so a flat degeneracy does not stall a sampler.
4. The ``sampler`` option decides how the posterior is described.

Parameter-file usage
--------------------

Use the ``jax`` optimizer keyword and select a sampler:

.. code-block:: ini

    [Optimizer]
    optimizer = jax
    sampler = laplace
    num_samples = 2000
    max_iterations = 200
    n_starts = 4
    n_scout = 256
    seed = 0

The aliases ``jax_laplace``, ``laplace``, and ``differentiable`` select the
same optimizer. The ``[Fitting]`` section is unchanged.

Samplers
--------

.. list-table::
    :header-rows: 1

    * - ``sampler``
      - Description
      - Evidence
    * - ``laplace``
      - Gaussian at the mode, using the Hessian covariance. Fast and
        untuned, but cannot represent curvature or multimodality.
      - No
    * - ``nuts``
      - NumPyro's No-U-Turn Sampler started at the mode and whitened by the
        Laplace covariance. Exact, equally weighted draws.
      - No
    * - ``smc``
      - Adaptive tempered sequential Monte Carlo with a fixed-length HMC
        kernel, or with the gradient-free affine-invariant ensemble stretch
        kernel when ``smc_ensemble_sweeps > 0``. Returns the posterior and the
        Bayesian evidence.
      - Yes

``smc`` also accepts ``smc_start = prior`` to explore a second mode the mode
search may have missed, and ``smc_modes > 1`` with ``n_starts > 1`` to build a
mixture proposal from the distinct modes found by the multi-start.

Main options
------------

- ``num_samples``: posterior draws for ``laplace`` and ``nuts``.
- ``max_iterations``: maximum L-BFGS mode-search steps.
- ``n_starts``: independent starting points for the mode search.
- ``n_scout``: prior draws evaluated to choose those starting points. A
  retrieval likelihood is flat over most of the prior, so a few hundred
  forward passes are a cheap way to seed the local fits.
- ``start_scale``: perturbation of the extra starts in unconstrained space.
- ``prior_dominated_sigma``: directions whose data error bar exceeds this many
  prior standard deviations are treated as prior dominated (default ``3``).
  Set it to ``None`` to disable the test.
- ``device``: JAX platform, for example ``cpu``. By default JAX uses the GPU
  when one is visible.
- ``seed``: seed for the posterior draws.
- ``num_particles``: particle count for ``smc``. The default is ``128``; use a
  larger value for a posterior comparable to a nested-sampling run.
- ``num_warmup`` and ``num_chains``: NUTS warm-up steps per chain and the
  number of chains.
- ``smc_target_ess`` and ``smc_hmc_steps``: the SMC effective-sample target
  and the leapfrog count.
- ``smc_ensemble_sweeps`` and ``smc_ensemble_a``: gradient-free
  Goodman--Weare stretch sweeps per SMC stage and their stretch parameter.
  A positive sweep count replaces the HMC kernel with an affine-invariant
  ensemble kernel that needs one forward likelihood per particle per sweep
  and no metric; the final ``smc_refresh_steps`` become extra sweeps at
  ``beta = 1``.

The full list of arguments and their meaning is in the
:class:`~taurex.differentiability.LaplaceOptimizer` API documentation.

Python interface
----------------

The optimizer can be driven directly from Python:

.. code-block:: python

    from taurex.differentiability import LaplaceOptimizer

    optimizer = LaplaceOptimizer(num_samples=2000, sampler="laplace")
    optimizer.set_model(model)
    optimizer.set_observed(observation)
    optimizer.enable_fit("planet_radius")
    optimizer.enable_fit("T")
    optimizer.update_model([0.82, 800.0])
    optimizer.compute_fit()

    samples = optimizer.get_samples(0)
    log_evidence = optimizer.log_evidence

The ``Atmosphere`` class exposes the differentiable forward pass itself:

.. code-block:: python

    from taurex.differentiability import Atmosphere

    atmosphere = Atmosphere(model, observation, fit_params=fit_params)
    spectrum = atmosphere.spectrum(theta)
    chi_squared = atmosphere.chi_squared(theta)

Output
------

The samplers expose ``get_solution``, ``get_samples``, and ``get_weights``, so
the output and post-processing code is the same as for the nested samplers.
``smc`` additionally fills ``log_evidence`` and ``log_evidence_error`` and
writes them under ``GlobalStats`` in the output file.

Modelling problems that affect gradient samplers
------------------------------------------------

The differentiable model deliberately reproduces TauREx's numpy forward model
rather than replacing it with a smoother approximation. Two features of that
model are numerically awkward for gradient-based samplers and are worth
documenting explicitly, because they are model choices as much as sampler
issues.

Piecewise-linear FlatMie cloud boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``FlatMie`` treats the cloud deck as a grey absorber between
``flat_topP`` and ``flat_bottomP``. On the discrete log-pressure grid, layer
``k`` receives the overlap

.. math::

    w_k = \max(0,\ \min(p_{k+1}, p_{\mathrm{top}})
                    - \max(p_k, p_{\mathrm{bottom}})).

The layer cross-section is ``w_k / max_j w_j`` times ``flat_mix_ratio``,
where ``p_k`` are log-pressure level boundaries. This matches
``FlatMieContribution.prepare_each`` to round-off. The function is continuous
in ``log10(flat_topP)``, but its slope jumps whenever the cloud top crosses a
pressure-layer edge, and the normalisation by ``max_j w_j`` adds further
non-differentiable switches. The spectrum is therefore piecewise linear, not
``C^1``, in the fitted cloud boundary.

Gradient samplers do not fail because the values are wrong; they fail because
the local Hessian across a slope jump is not a useful description of the
posterior. On the 50k retrieval the Laplace covariance had a condition ratio
of about three million, finite-difference Hessians mixed the cloud direction
with the rest of the covariance, and the HMC step collapsed to a few
thousandths of a posterior standard deviation. Most prior draws also sit near
some layer edge (only 26 of 8,083 scout draws passed the smooth-gradient
screen). MultiNest does not use gradients, so it is not affected by this
geometry.

Smoothing the overlap (for example with a sigmoid) is **not** a drop-in fix:
compared with the numpy model it changes the transit depth by up to 3.5% for
the thick deck used here, far above the measurement errors, and so changes the
likelihood, posterior and evidence. The exact piecewise-linear overlap is kept
deliberately.

How SMC handles it now
^^^^^^^^^^^^^^^^^^^^^^

- The exact forward model remains the target for every likelihood evaluation,
  importance weight and Metropolis test.
- ``LaplaceOptimizer`` detects fitted FlatMie boundary parameters
  (``flat_topP`` and ``flat_bottomP``, including the ``log_`` fit-name prefix)
  and supplements every SMC MCMC transition with a gradient-free symmetric
  random-walk Metropolis update on those coordinates in unconstrained space.
  The proposal uses only the exact target density, so it leaves the posterior
  invariant and can cross the slope jumps.
- The coordinate step size is the one-dimensional Gaussian random-walk optimum
  ``2.38`` times the conditional posterior standard deviation, obtained from
  the inverse metric diagonal. It is controlled by ``smc_kink_steps`` (default
  ``3``) and ``smc_kink_scale`` (default ``1``). Setting ``smc_kink_steps = 0``
  disables the additional move.
- The SMC adaptive proposal and population-based metric also avoid relying on
  the kinked Hessian as the sole description of the posterior geometry.
- With ``smc_ensemble_sweeps > 0`` the SMC rejuvenation is the Goodman--Weare
  stretch move instead of HMC. It is gradient-free, leaves the exact target
  invariant, and is affine invariant, so the piecewise-linear cloud boundary
  and the strong posterior correlations are sampled without differentiating
  either. Each sweep evaluates only forward likelihoods and costs one
  likelihood per particle, which is far cheaper than a gradient transition on
  the same model.

If the model itself is changed later, the physically cleaner alternatives
are to treat the cloud boundary as a continuous pressure integral or to use a
smoothly interpolated overlap. Either choice changes the forward values or
their discretisation and must be revalidated against the numpy model, the
data and the retrieved posterior.

Hydrostatic blow-up in the hot, extended corner
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a spherical atmosphere with isothermal temperature and
``g(r) = GM / r^2``, hydrostatic equilibrium gives

.. math::

    \frac{dP}{P} = -\frac{\mu g}{k_B T}\,dr
    \quad\Longrightarrow\quad
    \ln\frac{P(r)}{P_{\mathrm{bot}}}
    = \frac{R}{H}\left(\frac{R}{r} - 1\right),
    \qquad
    H = \frac{k_B T R^2}{G M \mu}.

As ``r`` goes to infinity the largest possible pressure drop is therefore
``-R/H``. If the requested top pressure satisfies
``ln(P_top/P_bot) < -R/H``, no finite altitude reaches it. For the 50k model
(``M = 0.12 M_J``, ``T`` up to 3000 K, ``R_p`` up to 1.5 ``R_J``) the ratio
``R/H`` is about 13, while the pressure grid from ``1e6`` Pa to ``1e-2`` Pa
asks for a drop of ``ln 1e-8``, about 18.4. In that corner the discrete
altitude recursion runs away, squared radii overflow and the old arithmetic
returns ``inf``/``nan``; the likelihood sanitisation then gives the point
zero weight, which is why it appeared as ``-inf``. It is a hydrostatic-domain
boundary in an extreme corner of the prior, not an opacity or cloud problem,
and the posterior carries effectively no mass there. The numpy reference path
still uses the original arithmetic and can emit overflow warnings at the same
points.

How it is handled now
^^^^^^^^^^^^^^^^^^^^^

The differentiable hydrostatic routine evaluates a reciprocal-radius
diagnostic recursion, ``y = R / r``,

.. math::

    y_i = \frac{y_{i-1}^2}{y_{i-1} + a_i},
    \qquad
    a_i = \frac{R L_i k_B T_{i-1}}{\mu_{i-1} G M},
    \qquad
    L_i = \ln\frac{P_{i-1}}{P_i}.

It stays positive wherever the hydrostatic solution exists and detects
divergence before a squared radius overflows. On the valid domain the
reference altitude arithmetic carries the values, so existing spectra and
gradients are unchanged; the reciprocal-radius result is used only as the
guard, and the intermediate altitude is capped solely to keep the divergent
branch finite until it is marked non-finite. A marked atmosphere returns
non-finite geometry and the existing likelihood sanitisation gives it zero
weight, the same target as before, but without overflow warnings or a NaN
poisoning the valid branch.

Clamping those points to a finite value, or silently narrowing the prior
bounds, would change the likelihood or prior normalisation and therefore the
evidence. That is why the invalid region is kept as a zero-likelihood domain
rather than replaced. If the model itself is revised later, one could instead
change the pressure-grid/prior domain, truncate the unattainable pressure
levels explicitly, or use a more general non-isothermal hydrostatic
integration; each is a model change and must be matched to the numpy model and
revalidated.

Current limitations
-------------------

The differentiable model implements the transmission geometry, not emission or
light-curve models. It supports:

- the ``Isothermal`` and ``NPoint`` temperature profiles;
- ``TaurexChemistry`` with ``ConstantGas`` mixing profiles;
- the ``Absorption``, ``Rayleigh``, ``CIA``, ``FlatMie``, and ``LeeMie``
  contributions;
- cross-section opacities (``opacity_method = xsec``), not k-tables;
- ``FluxBinner`` and ``NativeBinner``.

Anything outside this list raises ``NotImplementedError`` rather than silently
falling back to a different model. Use the numpy forward models and a nested
sampler for those cases.

Sampler references
------------------

If you use the differentiable samplers, cite the relevant papers for
``optax``/L-BFGS, NumPyro's NUTS, JAX, and blackjax in addition to the TauREx
framework papers. The citation page lists the framework and nested-sampler
references.
