.. _taurex3:

==========================
Relationship to TauREx 3
==========================

TauREx 4 is the current generation of the TauREx retrieval framework. It keeps
the TauREx 3 program, component interfaces, parameter-file format, priors,
bounds, and HDF5 output. Most of the user and development material therefore
applies unchanged to both versions.

To avoid maintaining two copies of the same pages, that shared material lives
in the TauREx 3 documentation. The reference sections in this guide either link
to the corresponding TauREx 3 page or keep only the TauREx 4 additions, with a
pointer to the upstream page.

TauREx 3 resources
------------------

- `TauREx 3 repository <https://github.com/taurex-space/taurex3>`_
- `TauREx 3 documentation <https://taurex3.readthedocs.io/>`_

Use these for the shared program reference: input files, chemistry,
temperature and pressure profiles, planets, stars, forward models,
observations, binning, instruments, fitting parameters, plotting, MPI, the
library, and the component-development guide.

Where a TauREx 4 page keeps local content, it reflects the feature set that is
actually available in TauREx 4. The upstream TauREx 3 page may describe
additional TauREx 3 features that have not been ported to TauREx 4.

TauREx 3 plugins
----------------

TauREx 4 does not support the external plugin ecosystem of TauREx 3. For
background on plugins in TauREx 3, see:

- `TauREx 3 plugin guide <https://taurex3.readthedocs.io/en/latest/user/plugins.html>`_
- `TauREx 3 plugin development <https://taurex3.readthedocs.io/en/latest/devel/plugins.html>`_
- `TauREx 3 plugin catalogue <https://taurex3.readthedocs.io/en/latest/plugins_cata.html>`_

Capabilities that were provided by plugins have either been integrated into the
TauREx 4 codebase or are not available.

What TauREx 4 adds
------------------

The TauREx 4 additions are limited to the differentiable backend:

- ``taurex.differentiability``: a JAX implementation of the transmission
  forward model that is traced and JIT-compiled.
- The ``jax`` optimizer keyword and the ``laplace``, ``nuts``, and ``smc``
  samplers.
- The ``smc`` Bayesian evidence, written under ``GlobalStats`` in the output
  file.

Everything else, including the input-file syntax and the output layout, is
shared with TauREx 3. See :ref:`differentiable` for the algorithm, the options,
the Python interface, and the current model limitations.

Migrating from TauREx 3
-----------------------

Existing TauREx 3 input files run unchanged. To use a differentiable sampler,
change only the ``[Optimizer]`` section:

.. code-block:: ini

    [Optimizer]
    optimizer = jax
    sampler = laplace

The fitting parameters, priors, and bounds in ``[Fitting]`` are reused by the
differentiable optimizer.

Notebooks
---------

The TauREx 4 notebooks cover the differentiable features and the reproduction
of TauREx 3. The introductory walkthroughs remain in the TauREx 3
documentation:

- `TauREx 3 notebook walkthroughs <https://taurex3.readthedocs.io/en/latest/user/practical_examples/notebooks.html>`_
- :ref:`notebook_walkthroughs` in this guide lists the TauREx 4 notebooks.
