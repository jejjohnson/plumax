# Changelog

## [0.8.0](https://github.com/jejjohnson/plumax/compare/v0.7.2...v0.8.0) (2027-01-02)


### ⚠ BREAKING CHANGES

* **geo:** PlumeShapeFilter() now keeps straight and small masks and drops winding ones. The defaults are min_area_px=0, min_fiber_to_major_ratio=0.0, max_fiber_to_major_ratio=1.25 and min_fiber_width=0.0. They were 50, 1.0, 10.0 and 1.0: pass those for the old behaviour.
* **priors:** load_inventory no longer takes supersample.
* **les_fvm:** FourDVarProblem is no longer built by hand. Its observations are a sesmax Observations (the array is observations.values), prior_sqrt_op is prior_sqrt, and analysis, incremental_analysis, dual_analysis, source_receptor_operator, whitened_prediction and whitened_observations are gone. sesmax-experiment is a new base dependency.
* **les_fvm:** GaussianSource and SurfaceFluxSource are gone; use make_gaussian_source and make_surface_flux_source. A source is called as source(t, state).
* **les_fvm:** EulerianForward4DVar.predict needs the `assim` extra, and its rhs_factory field is now build_model, which returns a sesmax_core.TermModel.

### Features

* **lagrangian:** iterate lognormal_inversion to its MAP with method="map" ([#550](https://github.com/jejjohnson/plumax/issues/550)) ([75ce625](https://github.com/jejjohnson/plumax/commit/75ce62597d38b4b81ba31e0c6a4720b35ed9d49e))
* **les_fvm:** build the transport model from sesmax-core terms ([#518](https://github.com/jejjohnson/plumax/issues/518)) ([0603e66](https://github.com/jejjohnson/plumax/commit/0603e66fae4929b186d20e5cab445b830d0f5bec)), refs [#232](https://github.com/jejjohnson/plumax/issues/232)
* **priors:** average an inventory by the exact overlap of its cells ([#525](https://github.com/jejjohnson/plumax/issues/525)) ([bea446c](https://github.com/jejjohnson/plumax/commit/bea446c930f617938584afef06e3147eb5bdcbf2)), refs [#434](https://github.com/jejjohnson/plumax/issues/434)


### Bug Fixes

* **geo:** give PlumeShapeFilter the paper's rule by default ([#546](https://github.com/jejjohnson/plumax/issues/546)) ([257d6b7](https://github.com/jejjohnson/plumax/commit/257d6b75e77976eab32a02f486d866be56f66d90))
* **lagrangian:** shorten the daytime gust memory of HannaTurbulence near the ground ([#562](https://github.com/jejjohnson/plumax/issues/562)) ([4c5205c](https://github.com/jejjohnson/plumax/commit/4c5205c667d83cdbaaf6104471ccf2e9991743d4))
* **les-fvm:** let 4d-var take receptors ([#529](https://github.com/jejjohnson/plumax/issues/529)) ([96cf3fa](https://github.com/jejjohnson/plumax/commit/96cf3fab0a4c3399a7a1e097bb23834e64630cfc))


### Code Refactoring

* **les_fvm:** make the 4D-Var a sesmax problem ([#521](https://github.com/jejjohnson/plumax/issues/521)) ([54580ce](https://github.com/jejjohnson/plumax/commit/54580ce64b10fca9f786ac6cdcd6da14596c2df9)), refs [#448](https://github.com/jejjohnson/plumax/issues/448)
* **les_fvm:** make the sources sesmax forcing terms ([#520](https://github.com/jejjohnson/plumax/issues/520)) ([e500e32](https://github.com/jejjohnson/plumax/commit/e500e32f391b659237d4fc211f39a1a2e4c33022)), refs [#446](https://github.com/jejjohnson/plumax/issues/446)

## [0.7.2](https://github.com/jejjohnson/plumax/compare/v0.7.1...v0.7.2) (2026-12-13)


### Features

* **geo:** add EffectiveWindSpeed for the IME effective wind speed ([#491](https://github.com/jejjohnson/plumax/issues/491)) ([87c256e](https://github.com/jejjohnson/plumax/commit/87c256ec43a69293334a3aed4b75556e199b2b13))
* **pipelines:** the EMIT methane chain v1 (EmitPlumes), from a gridded scene to plumes, looks and hashes ([#506](https://github.com/jejjohnson/plumax/issues/506)) ([67696ea](https://github.com/jejjohnson/plumax/commit/67696eaa9c83a3c2f2b61a8c6e399ae0f4ad931c)), closes [#503](https://github.com/jejjohnson/plumax/issues/503)
* **population:** add OverpassObservation, the probability of each overpass's outcome given the source's hidden state ([#500](https://github.com/jejjohnson/plumax/issues/500)) ([15a20cb](https://github.com/jejjohnson/plumax/commit/15a20cb5935e8874d0e7bcb40422eb837feed750)), closes [#489](https://github.com/jejjohnson/plumax/issues/489)
* **population:** add selection-corrected likelihoods that condition on the discovery or on at least one detection ([#501](https://github.com/jejjohnson/plumax/issues/501)) ([a9e584d](https://github.com/jejjohnson/plumax/commit/a9e584d856c9c08998c7234422fa96b4daf1c941)), closes [#490](https://github.com/jejjohnson/plumax/issues/490)
* **population:** fit_persistence, the switching-rate posterior of a set of overpass records ([#505](https://github.com/jejjohnson/plumax/issues/505)) ([0fd93bd](https://github.com/jejjohnson/plumax/commit/0fd93bdd1caaa5858e8e7a6ef8c9540609e71092)), closes [#504](https://github.com/jejjohnson/plumax/issues/504)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#481](https://github.com/jejjohnson/plumax/issues/481)) ([f7fdc8c](https://github.com/jejjohnson/plumax/commit/f7fdc8cefdc8d6a7903275a0136e3199d4e47e35)), closes [#473](https://github.com/jejjohnson/plumax/issues/473)
* **geo:** the pipeline hash of PlumeVetting sees its table, column grid and key, on pipekit-ops 0.4.3 and radtrax 0.2.4 ([#502](https://github.com/jejjohnson/plumax/issues/502)) ([854d271](https://github.com/jejjohnson/plumax/commit/854d271f4082aa304075e917e7bda76cf154ba60)), closes [#487](https://github.com/jejjohnson/plumax/issues/487)

## [0.7.1](https://github.com/jejjohnson/plumax/compare/v0.7.0...v0.7.1) (2026-12-05)


### Features

* **gauss_plume:** add ColumnPlumeKernel, a KernelLike view of ColumnPlume ([#480](https://github.com/jejjohnson/plumax/issues/480)) ([5ff235a](https://github.com/jejjohnson/plumax/commit/5ff235a391bd58a5885138494ac7f1c0c8d3483d)), closes [#475](https://github.com/jejjohnson/plumax/issues/475)
* **geo:** read CrossSectionalFlux transects through functax's trace_plan ([#479](https://github.com/jejjohnson/plumax/issues/479)) ([499399b](https://github.com/jejjohnson/plumax/commit/499399b9f4d12450e404079e337dffd1fcba8588)), closes [#474](https://github.com/jejjohnson/plumax/issues/474)
* **population:** add conditional persistency for Hawkes and renewal intensities ([#477](https://github.com/jejjohnson/plumax/issues/477)) ([1ebe36b](https://github.com/jejjohnson/plumax/commit/1ebe36b171b1998d658294a393ed7717eb8fee60)), closes [#476](https://github.com/jejjohnson/plumax/issues/476)

## [0.7.0](https://github.com/jejjohnson/plumax/compare/v0.6.0...v0.7.0) (2026-11-28)


### ⚠ BREAKING CHANGES

* **coupled:** CoupledPrior.row_operator is removed; use CoupledPrior.covariance_operator, which acts on the flat (D_θ,) control. StackedObservations.batch returns a (1, D_y) batch and obs_cov_op a (D_y,) operator.
* **coupled:** RadianceObservationOperator is an eqx.Module whose constructor takes the table positionally and exactly one of srf and nu_obs; vmr_background is gone from it and from RadtranObservationOperator. predict, predict_single and linearize_single return JAX arrays, and grids outside the table raise DomainError when the operator is built.

### Features

* **les_fvm:** solve the PSAS path of solve_4dvar on vardax's DualThreeDVar ([#470](https://github.com/jejjohnson/plumax/issues/470)) ([57c597f](https://github.com/jejjohnson/plumax/commit/57c597fba022891e1f81d3cf7fd173cd8555e6f5)), closes [#246](https://github.com/jejjohnson/plumax/issues/246)


### Code Refactoring

* **coupled:** solve the coupled inversion on a flat state, with Gauss–Newton through vardax ([#469](https://github.com/jejjohnson/plumax/issues/469)) ([98788a2](https://github.com/jejjohnson/plumax/commit/98788a28a378e043056d320066cd9bef80dd8788)), closes [#186](https://github.com/jejjohnson/plumax/issues/186)
* **coupled:** the radiance operator runs on radtrax's RadianceObservationModel, in JAX, with one table lookup ([#468](https://github.com/jejjohnson/plumax/issues/468)) ([b1cf67c](https://github.com/jejjohnson/plumax/commit/b1cf67c604e0dcbf37c00530c4a8a808e3369b49)), closes [#433](https://github.com/jejjohnson/plumax/issues/433)

## [0.6.0](https://github.com/jejjohnson/plumax/compare/v0.5.0...v0.6.0) (2026-11-28)


### ⚠ BREAKING CHANGES

* **adapters:** plumax.adapters.EulerianForwardModel is removed; use integrix.march.DiffraxForwardModel(rhs, solver=diffrax.Euler(), dt0=..., dt=...).
* **population:** log_gauss_hermite, log_simpson, pareto_smoothed_log_weights and effective_sample_size are no longer in plumax.population; import them from integrix.expect.
* **population:** event_from_posterior no longer accepts an object with only mean and covariance; it needs emission_rate and emission_std.
* **coupled:** AVOGADRO_PER_MOL and CM2_PER_M2 are removed; use geophysix.columns.convert. CoupledPrior.from_std raises ControlBlockError.

### Bug Fixes

* **deps:** the pipekit-array-v0.3.0 set and tracerax v0.2.0, with the staggered positions given to cgrid_grids ([#456](https://github.com/jejjohnson/plumax/issues/456)) ([b14cd8b](https://github.com/jejjohnson/plumax/commit/b14cd8b7ca7d07056c8fb2840563b4fbe9124abf))


### Performance Improvements

* **lagrangian:** ensemble_footprints runs one compiled footprint per member, as FootprintSimulator does ([#464](https://github.com/jejjohnson/plumax/issues/464)) ([d8de339](https://github.com/jejjohnson/plumax/commit/d8de339b255813f2691e6439b07878bb6496d86c)), closes [#431](https://github.com/jejjohnson/plumax/issues/431)


### Code Refactoring

* **adapters:** replace EulerianForwardModel with integrix.march.DiffraxForwardModel ([#467](https://github.com/jejjohnson/plumax/issues/467)) ([bcf29e3](https://github.com/jejjohnson/plumax/commit/bcf29e3a2fa6459845ba41f6900b6aeb463f071f)), closes [#231](https://github.com/jejjohnson/plumax/issues/231)
* **coupled:** unit conversions from geophysix, one plume response, one plume length and one diagonal prior builder ([#462](https://github.com/jejjohnson/plumax/issues/462)) ([13e7c8e](https://github.com/jejjohnson/plumax/commit/13e7c8e1c75d0f834c8c01fd8a467bf6ac02c06f)), closes [#430](https://github.com/jejjohnson/plumax/issues/430)
* **population:** remove the deprecated integrix.expect aliases ([#466](https://github.com/jejjohnson/plumax/issues/466)) ([6b7944f](https://github.com/jejjohnson/plumax/commit/6b7944f3ae3122f3913a1ca5b839577ab7131f71)), closes [#283](https://github.com/jejjohnson/plumax/issues/283)
* **population:** the catalog reads each posterior's own summary, the marks share one lognormal tail block, and the Hermite nodes come from gaussx ([#465](https://github.com/jejjohnson/plumax/issues/465)) ([410477a](https://github.com/jejjohnson/plumax/commit/410477ab5f78b1212eab7b720462737b9cde564d)), closes [#432](https://github.com/jejjohnson/plumax/issues/432)

## [0.5.0](https://github.com/jejjohnson/plumax/compare/v0.4.1...v0.5.0) (2026-11-26)


### ⚠ BREAKING CHANGES

* **gauss_puff:** release times count whole intervals exactly and keep the default float dtype ([#455](https://github.com/jejjohnson/plumax/issues/455))
* **population:** phase_hours and peak_day put the peak where they say, in place of a quarter period later ([#453](https://github.com/jejjohnson/plumax/issues/453))
* **les_fvm:** the periodic seam is advected like any other face, through gridax's bc= ([#438](https://github.com/jejjohnson/plumax/issues/438))
* **lagrangian:** the particles, the gridded wind, the deposits and the footprint come from tracerax ([#412](https://github.com/jejjohnson/plumax/issues/412))

### Bug Fixes

* **coupled:** the prior-free bound finds its null space on F scaled to unit diagonal, so a block's units no longer hide the others ([#443](https://github.com/jejjohnson/plumax/issues/443)) ([f1f6fe9](https://github.com/jejjohnson/plumax/commit/f1f6fe9da0d90199934db8e29b2237b1e9a6128d)), closes [#416](https://github.com/jejjohnson/plumax/issues/416)
* **gauss_plume:** the wind gradient is finite in calm air, and a NaN input gives a NaN plume rise, through pipekit-array's safe functions ([#450](https://github.com/jejjohnson/plumax/issues/450)) ([39f4c3f](https://github.com/jejjohnson/plumax/commit/39f4c3f11b1b99178b472ab658cfe6a14334df18)), closes [#420](https://github.com/jejjohnson/plumax/issues/420)
* **gauss_puff:** release times count whole intervals exactly and keep the default float dtype ([#455](https://github.com/jejjohnson/plumax/issues/455)) ([ae9676d](https://github.com/jejjohnson/plumax/commit/ae9676d9175b1ce029093e9023a5a8a37f1cc328)), closes [#425](https://github.com/jejjohnson/plumax/issues/425)
* **gauss_puff:** the puff wind integrals are exact on a piecewise-linear wind and differentiable, on integrix ([#454](https://github.com/jejjohnson/plumax/issues/454)) ([26d036f](https://github.com/jejjohnson/plumax/commit/26d036f0bd9e0ab9a78f29c7a7a385254f0cabc3)), closes [#419](https://github.com/jejjohnson/plumax/issues/419)
* **les_fvm:** stable_step_bound is integrix's stable_step, so a negative speed counts by its size and a NaN or negative input is refused ([#440](https://github.com/jejjohnson/plumax/issues/440)) ([e5dcbfc](https://github.com/jejjohnson/plumax/commit/e5dcbfc2ec5ce3169436623b2341bf9079fda607)), closes [#422](https://github.com/jejjohnson/plumax/issues/422)
* **les_fvm:** the periodic seam is advected like any other face, through gridax's bc= ([#438](https://github.com/jejjohnson/plumax/issues/438)) ([0a6f568](https://github.com/jejjohnson/plumax/commit/0a6f568020de87f237607431a19afd9eec7369ba)), closes [#415](https://github.com/jejjohnson/plumax/issues/415)
* **met:** load_wrf with a LocalFrame refuses points outside the WRF mass points, through functax's locate_curvilinear ([#452](https://github.com/jejjohnson/plumax/issues/452)) ([e5eeafe](https://github.com/jejjohnson/plumax/commit/e5eeafe12d45219b09a29f932eb9058a9172d797)), closes [#423](https://github.com/jejjohnson/plumax/issues/423)
* **population:** detection probabilities keep their lower tail, through ndtr and expm1, in place of one minus a tail ([#451](https://github.com/jejjohnson/plumax/issues/451)) ([58c31e8](https://github.com/jejjohnson/plumax/commit/58c31e8538b26c2f8902dd7bb3a23ad79c81e7d1)), closes [#421](https://github.com/jejjohnson/plumax/issues/421)
* **population:** phase_hours and peak_day put the peak where they say, in place of a quarter period later ([#453](https://github.com/jejjohnson/plumax/issues/453)) ([f783852](https://github.com/jejjohnson/plumax/commit/f783852870fc3f2dc5e9d79150632a303840bda5)), closes [#437](https://github.com/jejjohnson/plumax/issues/437)
* **priors:** load_inventory and load_era5 refuse an unevenly spaced latitude axis, a missing row among them, as they refuse longitudes ([#449](https://github.com/jejjohnson/plumax/issues/449)) ([5130e2e](https://github.com/jejjohnson/plumax/commit/5130e2ead3561d94db5191470778fbc4fbd250b8)), closes [#417](https://github.com/jejjohnson/plumax/issues/417)
* **priors:** per_tile_background refuses a receptor without a finite position, which it used to put into tile (0, 0) ([#444](https://github.com/jejjohnson/plumax/issues/444)) ([b4e9980](https://github.com/jejjohnson/plumax/commit/b4e9980fb82620c531e98452f58fe1c4418acf8f)), closes [#418](https://github.com/jejjohnson/plumax/issues/418)
* **shared:** require_positive skips a tuple, list or dict that holds a tracer, through pipekit_ops.is_traced ([#439](https://github.com/jejjohnson/plumax/issues/439)) ([419f9a7](https://github.com/jejjohnson/plumax/commit/419f9a77dc6e9e8ea4ea33ea174210b31d9f25d0)), closes [#424](https://github.com/jejjohnson/plumax/issues/424)


### Code Refactoring

* **lagrangian:** the particles, the gridded wind, the deposits and the footprint come from tracerax ([#412](https://github.com/jejjohnson/plumax/issues/412)) ([20c923b](https://github.com/jejjohnson/plumax/commit/20c923ba50630ed394d3638fde5b180e184d2322))

## [0.4.1](https://github.com/jejjohnson/plumax/compare/v0.4.0...v0.4.1) (2026-11-25)


### Bug Fixes

* **les_fvm:** the adaptive solvers never step past the stability limit ([#406](https://github.com/jejjohnson/plumax/issues/406)) ([fe10bc5](https://github.com/jejjohnson/plumax/commit/fe10bc5f6335f069fce7c86d189a817a2171a983))

## [0.4.0](https://github.com/jejjohnson/plumax/compare/v0.3.1...v0.4.0) (2026-11-25)


### ⚠ BREAKING CHANGES

* **les_fvm:** take the vertical conditions, the periodic wraps and the vertical terms from gridax ([#402](https://github.com/jejjohnson/plumax/issues/402))
* **les_fvm:** build the Eulerian model on gridax in place of finitevolx ([#399](https://github.com/jejjohnson/plumax/issues/399))

### Code Refactoring

* **les_fvm:** build the Eulerian model on gridax in place of finitevolx ([#399](https://github.com/jejjohnson/plumax/issues/399)) ([dfd9ee4](https://github.com/jejjohnson/plumax/commit/dfd9ee4a65c4e4a222c9badf933583960dc06dab))
* **les_fvm:** take the vertical conditions, the periodic wraps and the vertical terms from gridax ([#402](https://github.com/jejjohnson/plumax/issues/402)) ([c3e692d](https://github.com/jejjohnson/plumax/commit/c3e692d40c0799c1352071db3421e90fd5b23a51))

## [0.3.1](https://github.com/jejjohnson/plumax/compare/v0.3.0...v0.3.1) (2026-11-24)


### Bug Fixes

* **gauss_puff:** annotate with np.ndarray so the inference modules import under the type-check hook in any order ([#383](https://github.com/jejjohnson/plumax/issues/383)) ([9a54001](https://github.com/jejjohnson/plumax/commit/9a540015d9bdc1f1b552088243ee71097648e281))
* **tests:** the gauss_puff float32 test gives the suite its x64 back ([#382](https://github.com/jejjohnson/plumax/issues/382)) ([9bc51a2](https://github.com/jejjohnson/plumax/commit/9bc51a2649885cc2c7ec71d713d858ad0e12556a))

## [0.3.0](https://github.com/jejjohnson/plumax/compare/v0.2.6...v0.3.0) (2026-11-19)


### ⚠ BREAKING CHANGES

* **shared:** PlumeVetting, GaussianPlume, GaussianPuff and LagrangianDispersion no longer accept positional arguments, and plumax.geo operators reject JAX-backed GeoArrays.

### Features

* **obs:** plume-scene ingest with the sensitivity as the averaging kernel and a per-pixel noise ([#298](https://github.com/jejjohnson/plumax/issues/298)) ([b37e920](https://github.com/jejjohnson/plumax/commit/b37e9209654daffd19ffb5d77bf1c0aefdc501f7))


### Code Refactoring

* **shared:** one traced-aware validation helper replaces the hand-written positivity checks ([#354](https://github.com/jejjohnson/plumax/issues/354)) ([1505692](https://github.com/jejjohnson/plumax/commit/15056927b9a5b3db5857a2ef222ef6543f4573c5)), closes [#352](https://github.com/jejjohnson/plumax/issues/352)

## [0.2.6](https://github.com/jejjohnson/plumax/compare/v0.2.5...v0.2.6) (2026-11-18)


### Features

* **coupled:** control blocks declared by the backend, with the line density and with_wind ([#282](https://github.com/jejjohnson/plumax/issues/282)) ([290f31f](https://github.com/jejjohnson/plumax/commit/290f31f4ebc66513b487ede0cbb2a367acb259c2))
* **coupled:** starting values from the mask, a multistart over the source, and fit diagnostics ([#285](https://github.com/jejjohnson/plumax/issues/285)) ([67bd85e](https://github.com/jejjohnson/plumax/commit/67bd85e3b7fd51727b997da3e7574b63a98accf9)), closes [#271](https://github.com/jejjohnson/plumax/issues/271)
* **gauss_plume:** a closed-form column plume with a fitted power-law width ([#278](https://github.com/jejjohnson/plumax/issues/278)) ([47752a2](https://github.com/jejjohnson/plumax/commit/47752a203e4aff360c727e2b4390f4b0c6a35fb8))
* **gauss_plume:** a meandering centreline as a control block with a smoothness prior ([#284](https://github.com/jejjohnson/plumax/issues/284)) ([45e78a6](https://github.com/jejjohnson/plumax/commit/45e78a679f58d47960b05764b00f5afa7cecf3d0)), closes [#270](https://github.com/jejjohnson/plumax/issues/270)
* **geo:** cross-plume transects with per-slice line density, centre and width ([#287](https://github.com/jejjohnson/plumax/issues/287)) ([16364d3](https://github.com/jejjohnson/plumax/commit/16364d3eebaeb2ae88fc5af21d2427bdcba2e7ec))

## [0.2.5](https://github.com/jejjohnson/plumax/compare/v0.2.4...v0.2.5) (2026-11-10)


### Features

* **population:** add time-of-day bins as a shift of the detection threshold ([#239](https://github.com/jejjohnson/plumax/issues/239)) ([c2e2575](https://github.com/jejjohnson/plumax/commit/c2e2575faef2c2683c9162d51a7e2b9436cc5b6d))

## [0.2.4](https://github.com/jejjohnson/plumax/compare/v0.2.3...v0.2.4) (2026-11-04)


### Features

* **coupled:** add masked-k multi-source handling across instruments ([#236](https://github.com/jejjohnson/plumax/issues/236)) ([0507550](https://github.com/jejjohnson/plumax/commit/0507550c91bcd2120166b7a2521574bcddbda36b))
* **les_fvm:** add a per-cell surface flux control with a matern prior ([#226](https://github.com/jejjohnson/plumax/issues/226)) ([67788e9](https://github.com/jejjohnson/plumax/commit/67788e9b617a79b013812cebbe25986e9b5fb7dc))
* **les_fvm:** add initial concentration and inflow scaling to the 4d-var control ([#227](https://github.com/jejjohnson/plumax/issues/227)) ([a92f9a1](https://github.com/jejjohnson/plumax/commit/a92f9a136c01c25fb346b80668d7bc3f775341a9))
* **les_fvm:** add monin-obukhov and smagorinsky eddy diffusivity ([#221](https://github.com/jejjohnson/plumax/issues/221)) ([efc6bf3](https://github.com/jejjohnson/plumax/commit/efc6bf3fddba59b752b04bbf394462a05ef129ac)), closes [#94](https://github.com/jejjohnson/plumax/issues/94)
* **les_fvm:** route solve_4dvar through gauss-newton on vardax ([#229](https://github.com/jejjohnson/plumax/issues/229)) ([1181678](https://github.com/jejjohnson/plumax/commit/1181678b37869131f32f7902783b425e247e6c28))
* **population:** add multi-satellite pod union and hierarchical calibration prior ([#233](https://github.com/jejjohnson/plumax/issues/233)) ([296e30d](https://github.com/jejjohnson/plumax/commit/296e30d708fbbc5a2421b1f2a9f334ec0d21ceff))
* **population:** add persistency metrics for a fitted intensity ([#222](https://github.com/jejjohnson/plumax/issues/222)) ([f3b129a](https://github.com/jejjohnson/plumax/commit/f3b129a6b122a2b2f177a484aac8fc6599356a23)), closes [#112](https://github.com/jejjohnson/plumax/issues/112)
* **population:** add simulation-based calibration and prior-swap harnesses ([#235](https://github.com/jejjohnson/plumax/issues/235)) ([c8fe472](https://github.com/jejjohnson/plumax/commit/c8fe472bbf9ea9f6dda33b20c977ca5c3a37a679))
* **population:** add total-emission estimator with missing-mass correction ([#223](https://github.com/jejjohnson/plumax/issues/223)) ([228494e](https://github.com/jejjohnson/plumax/commit/228494e3ba18569185c1856dee3361d2c50f6cc1)), closes [#113](https://github.com/jejjohnson/plumax/issues/113)


### Bug Fixes

* **ci:** stop the full test job running out of memory ([#214](https://github.com/jejjohnson/plumax/issues/214)) ([61697f5](https://github.com/jejjohnson/plumax/commit/61697f52fcaa07691d6b88faeecdbccde6617472))


### Performance Improvements

* **lagrangian:** compile the footprint simulator once ([#224](https://github.com/jejjohnson/plumax/issues/224)) ([c5dcf15](https://github.com/jejjohnson/plumax/commit/c5dcf151d44eb56a78c841016586b55f8c6c54a8))
* **lagrangian:** hold the footprint dataset cache in memory ([#216](https://github.com/jejjohnson/plumax/issues/216)) ([99605de](https://github.com/jejjohnson/plumax/commit/99605dee7826307c652b62fbb44ab5c2ce2de39f))

## [0.2.3](https://github.com/jejjohnson/plumax/compare/v0.2.2...v0.2.3) (2026-11-04)


### Features

* **coupled:** nonlinear end-to-end inversion through the radiance operator, on vardax ([#196](https://github.com/jejjohnson/plumax/issues/196)) ([9c780b8](https://github.com/jejjohnson/plumax/commit/9c780b8f3362698eac66ef05fd501b60727f9e85)), closes [#102](https://github.com/jejjohnson/plumax/issues/102)
* **coupled:** per-instrument quality-flag aggregator feeding R and the masks ([#195](https://github.com/jejjohnson/plumax/issues/195)) ([beb35b9](https://github.com/jejjohnson/plumax/commit/beb35b91b48d65bff5a97674c6edcf15049e43c5)), closes [#105](https://github.com/jejjohnson/plumax/issues/105)
* **coupled:** tier II and tier III transport backends for CoupledForward ([#194](https://github.com/jejjohnson/plumax/issues/194)) ([a63b4ff](https://github.com/jejjohnson/plumax/commit/a63b4ffde5d1bacc58efa8613e52b3f68f9dcc35)), closes [#101](https://github.com/jejjohnson/plumax/issues/101)
* **gauss_plume:** briggs plume rise for buoyant and momentum sources ([#190](https://github.com/jejjohnson/plumax/issues/190)) ([8565b7e](https://github.com/jejjohnson/plumax/commit/8565b7eceab0fb1fda22c90c66e94d3e48667fba)), closes [#82](https://github.com/jejjohnson/plumax/issues/82)
* **gauss_plume:** masked-K multi-source inference ([#191](https://github.com/jejjohnson/plumax/issues/191)) ([2a9cee9](https://github.com/jejjohnson/plumax/commit/2a9cee901b615cbedd646a5aa19e64ed0222f028))
* **gauss_plume:** pick the Pasquill–Gifford class from the Obukhov and roughness lengths (Golder 1972) ([#211](https://github.com/jejjohnson/plumax/issues/211)) ([c0bd98a](https://github.com/jejjohnson/plumax/commit/c0bd98ac572323ae29f0200bb70cc88e001fd092)), closes [#86](https://github.com/jejjohnson/plumax/issues/86)
* **gauss_plume:** student-t and heteroscedastic observation noise for Tier I inference ([#189](https://github.com/jejjohnson/plumax/issues/189)) ([0d7b2cb](https://github.com/jejjohnson/plumax/commit/0d7b2cb68f42d304ffa21706b79503fc4ab5fa24)), closes [#84](https://github.com/jejjohnson/plumax/issues/84)
* **lagrangian:** footprint emulator with vardax calibration gates and emulator-based inversion ([#202](https://github.com/jejjohnson/plumax/issues/202)) ([d3c2677](https://github.com/jejjohnson/plumax/commit/d3c26771bb4004440f3be94c1cfc227907f6d18c))
* **population:** importance-corrected TMTPP mark likelihood with ESS diagnostic and log-space quadrature ([#201](https://github.com/jejjohnson/plumax/issues/201)) ([f0d46e6](https://github.com/jejjohnson/plumax/commit/f0d46e65fcc05f1f50e68690f0b4ef7da2f9b711)), closes [#108](https://github.com/jejjohnson/plumax/issues/108)
* **population:** mark registry with lognormal, lognormal-Pareto and mixture families ([#200](https://github.com/jejjohnson/plumax/issues/200)) ([99a18c1](https://github.com/jejjohnson/plumax/commit/99a18c1becb8357cc3a0a48567f58d5708cd3eac)), closes [#109](https://github.com/jejjohnson/plumax/issues/109)
* **population:** per-event posterior payload v2 from every tier ([#199](https://github.com/jejjohnson/plumax/issues/199)) ([bb9fa86](https://github.com/jejjohnson/plumax/commit/bb9fa8615ba21da15105d18e7b27f010724cbf46)), closes [#107](https://github.com/jejjohnson/plumax/issues/107)
* **population:** run the intensity and POD registries on xtremax point processes ([#198](https://github.com/jejjohnson/plumax/issues/198)) ([6413d12](https://github.com/jejjohnson/plumax/commit/6413d12acda5f0f66cbcac09d143e16b136566ed)), closes [#106](https://github.com/jejjohnson/plumax/issues/106)


### Bug Fixes

* **lagrangian:** match the stable and neutral Hanna profiles to Stohl et al. (2005) and FLEXPART ([#210](https://github.com/jejjohnson/plumax/issues/210)) ([9ae3a22](https://github.com/jejjohnson/plumax/commit/9ae3a229510673175cb38827482a83b929948430)), closes [#209](https://github.com/jejjohnson/plumax/issues/209)

## [0.2.2](https://github.com/jejjohnson/plumax/compare/v0.2.1...v0.2.2) (2026-10-30)


### Features

* **gauss_plume:** one column + averaging-kernel observation shared by every tier ([#179](https://github.com/jejjohnson/plumax/issues/179)) ([8ce7ebf](https://github.com/jejjohnson/plumax/commit/8ce7ebf40ffa8971f6b9f91d03a81178fb93baa8)), closes [#83](https://github.com/jejjohnson/plumax/issues/83)
* **geo:** plumax.geo with the ten plume operators from geotoolz ([#177](https://github.com/jejjohnson/plumax/issues/177)) ([68ea412](https://github.com/jejjohnson/plumax/commit/68ea412728f81c70340e6aecc824a522049cfd87))
* **geo:** PlumeVetting, plume vetting on GeoTensors in plumax.geo ([#178](https://github.com/jejjohnson/plumax/issues/178)) ([7974adb](https://github.com/jejjohnson/plumax/commit/7974adbd81ae19a0aba1a01e1b4493ef88eeb9be)), closes [#157](https://github.com/jejjohnson/plumax/issues/157)
* **lagrangian:** gridded C-grid wind sampled at each particle ([#180](https://github.com/jejjohnson/plumax/issues/180)) ([654e9a5](https://github.com/jejjohnson/plumax/commit/654e9a5dc9d953e84d3ff574f4d1c6d6ecc7099f)), closes [#88](https://github.com/jejjohnson/plumax/issues/88)
* **lagrangian:** met-ensemble footprints and the inversion over them ([#181](https://github.com/jejjohnson/plumax/issues/181)) ([84eb653](https://github.com/jejjohnson/plumax/commit/84eb653d133048a657a621039f98a435c3898416)), closes [#89](https://github.com/jejjohnson/plumax/issues/89)

## [0.2.1](https://github.com/jejjohnson/plumax/compare/v0.2.0...v0.2.1) (2026-10-28)


### Features

* **inversion:** run the Tier II and Tier III source inversions on vardax ([#171](https://github.com/jejjohnson/plumax/issues/171)) ([da1c5ae](https://github.com/jejjohnson/plumax/commit/da1c5aeba405413a202807b662c446c7717dc051))
* **vetting:** add null_masks and null_pvalue, a per-scene null over the plume's shape ([#166](https://github.com/jejjohnson/plumax/issues/166)) ([2135084](https://github.com/jejjohnson/plumax/commit/213508459823c81b8392c7f4cabb64de2f54afad)), closes [#155](https://github.com/jejjohnson/plumax/issues/155)
* **vetting:** add select_seeds and background_pool, a candidate's seeds and pool ([#165](https://github.com/jejjohnson/plumax/issues/165)) ([a6bfcac](https://github.com/jejjohnson/plumax/commit/a6bfcacedf54b8ed7bfb1a0844e17da06ccb6da9))
* **vetting:** add vet_candidate and VettingResult, one candidate on radtrax's absorption-shape test ([#167](https://github.com/jejjohnson/plumax/issues/167)) ([44b1142](https://github.com/jejjohnson/plumax/commit/44b11428c12bc42393924bc109ecebbca163ed1e)), closes [#156](https://github.com/jejjohnson/plumax/issues/156)

## [0.2.0](https://github.com/jejjohnson/plumax/compare/v0.1.2...v0.2.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* **met:** load_wrf needs `pip install 'plumax[io]'`, and an XTIME-only file now also needs the SIMULATION_START_DATE attribute (every wrfout carries Times).
* plumax.radtran, plumax.hapi_lut, plumax.assimilation and plumax.matched_filter raise ImportError, and the package root no longer exports radtran or hapi_lut. Use radtrax.slab (forward models, constants, nB-LUT), radtrax.instrument (SpectralResponseFunction, PointSpreadFunction, GroundSamplingDistance), radtrax.spectroscopy.hitran and radtrax.spectroscopy.tables (HITRAN tables, Beer-Lambert on a table; install radtrax[hitran]), radtrax.retrieval.var3d and radtrax.retrieval.matched_filter. The plumax[hapi] extra is gone.
* **radtran:** plumax.radtran no longer exports trimmed_mean_spectrum, robust_lowrank_covariance, matched_filter_pixel/_image/_snr, their _op variants, build_lowrank_covariance_operator or the target_* constructors; use plumax.matched_filter (background, core, target) instead.

### Features

* **background:** randomized SVD via gaussx ([#129](https://github.com/jejjohnson/plumax/issues/129)) ([63d59e4](https://github.com/jejjohnson/plumax/commit/63d59e438d10535def8249e4c5e16b8b67deb6dc))
* **coupled:** plume-to-radiance through radtrax's layered ForwardModel ([#140](https://github.com/jejjohnson/plumax/issues/140)) ([919c995](https://github.com/jejjohnson/plumax/commit/919c9951b02e80ce12eee167577c08359de040dc))
* depend on radtrax and re-point coupled ([#138](https://github.com/jejjohnson/plumax/issues/138)) ([b38a4d5](https://github.com/jejjohnson/plumax/commit/b38a4d5f8b4748284090e1c102e5f27c36b53e18))
* **met:** load ERA5 onto a LocalFrame-placed analysis grid ([#148](https://github.com/jejjohnson/plumax/issues/148)) ([64defb7](https://github.com/jejjohnson/plumax/commit/64defb7720e3d40bd604ba0d7682da406e2c1409))
* **met:** local UTM frame (LocalFrame), shared clock (TimeAxis), and WRF placement by lat/lon ([#147](https://github.com/jejjohnson/plumax/issues/147)) ([dd233fc](https://github.com/jejjohnson/plumax/commit/dd233fcf98ec18f15d37d449999f947c5d04790b))
* **met:** read wrfout through xrtoolz behind a plumax[io] extra ([#146](https://github.com/jejjohnson/plumax/issues/146)) ([030c978](https://github.com/jejjohnson/plumax/commit/030c978cad3bccc5292b8703e4a7b6a78a959d6d)), closes [#69](https://github.com/jejjohnson/plumax/issues/69)
* **met:** surface-layer similarity (Monin–Obukhov), bulk-Richardson PBL height, Hanna factory ([#149](https://github.com/jejjohnson/plumax/issues/149)) ([7d22111](https://github.com/jejjohnson/plumax/commit/7d221114914707827fd26d73dde059a963afe029))
* **obs:** ingest TROPOMI, EMIT and GHGSat L2 into coupled.Instrument ([#150](https://github.com/jejjohnson/plumax/issues/150)) ([29af24c](https://github.com/jejjohnson/plumax/commit/29af24c584daa0085a6b781a8202be5290c0cdba))
* **priors:** inventory prior mean on the analysis grid, per-tile background ([#151](https://github.com/jejjohnson/plumax/issues/151)) ([0c4b997](https://github.com/jejjohnson/plumax/commit/0c4b997b23a3a912d888519b68d008b2f4503c24))


### Miscellaneous

* **radtran:** retire radtran's matched-filter half in favour of matched_filter.core ([#137](https://github.com/jejjohnson/plumax/issues/137)) ([6e39aab](https://github.com/jejjohnson/plumax/commit/6e39aabe042e1242febd0948eb9f7c702547d8ee))
* remove radtran, hapi_lut, assimilation and matched_filter (moved to radtrax) ([#139](https://github.com/jejjohnson/plumax/issues/139)) ([ebc9d75](https://github.com/jejjohnson/plumax/commit/ebc9d75b1432b960174a86de2f1f023ff037ba79))

## [0.1.2](https://github.com/jejjohnson/plumax/compare/v0.1.1...v0.1.2) (2026-09-26)


### Features

* roadmap status refresh, pinned git dependencies, and the MetField wrfout loader ([#116](https://github.com/jejjohnson/plumax/issues/116)) ([46fd747](https://github.com/jejjohnson/plumax/commit/46fd74721150a4dbc9ca8aa492a169a8a8b515ec))
* tier V.B: Intensity, POD, and paradox modules with theory & notebooks ([#125](https://github.com/jejjohnson/plumax/issues/125)) ([7419a9e](https://github.com/jejjohnson/plumax/commit/7419a9ec35ad9db7a934757d32354ffd58e681e1))

## [0.1.1](https://github.com/jejjohnson/plumax/compare/v0.1.0...v0.1.1) (2026-08-19)


### Features

* bootstrap plumax — scaffold, forward-model port, pipekit layer, and design docs ([#7](https://github.com/jejjohnson/plumax/issues/7)) ([847b106](https://github.com/jejjohnson/plumax/commit/847b106276513d5139c84b6290ba69efa0fe6ad5))
* coupled RTM observation operator — nonlinear + linearised (Beer–Lambert + SRF) ([#13](https://github.com/jejjohnson/plumax/issues/13)) ([e4b56c8](https://github.com/jejjohnson/plumax/commit/e4b56c864d00e05e82c00b9d6579ee87d9bcfd99))
* **les_fvm:** honor lateral BCs in horizontal advection & diffusion ([#59](https://github.com/jejjohnson/plumax/issues/59)) ([61ff2c9](https://github.com/jejjohnson/plumax/commit/61ff2c9a7ffb81a99ccb99556657189b1639e0fa))
* tier II model-based source inversion (Gaussian + lognormal, Matérn-3/2 prior) ([#8](https://github.com/jejjohnson/plumax/issues/8)) ([a318529](https://github.com/jejjohnson/plumax/commit/a3185298450a600cc75ff5a087817ce26ab1fe11))
* tier III 4D-Var posterior covariance (Gauss-Newton Hessian via gaussx) ([#12](https://github.com/jejjohnson/plumax/issues/12)) ([34f7e83](https://github.com/jejjohnson/plumax/commit/34f7e83b66b175b63cbd8ae905a4ed2323a03283))
* tier IV coupled multi-instrument fusion (Tier I + averaging kernel, v1) ([#10](https://github.com/jejjohnson/plumax/issues/10)) ([ec05a5f](https://github.com/jejjohnson/plumax/commit/ec05a5f127cdc4fc2f211e01b83012b10b64ac6f))
* tier V population — cross-tier catalog adapter + size distribution + point process ([#14](https://github.com/jejjohnson/plumax/issues/14)) ([a530486](https://github.com/jejjohnson/plumax/commit/a530486f16693e765dbdd12b0505c84c952d14eb))
* wire the tier III Eulerian 4D-Var loop end-to-end ([#9](https://github.com/jejjohnson/plumax/issues/9)) ([2fce40a](https://github.com/jejjohnson/plumax/commit/2fce40a3d243671b08b5e7067b34e78a8e99f997))


### Bug Fixes

* **gauss_plume/puff:** correct PG class-A σ_z, conserve puff mass, share wind solve (epic [#20](https://github.com/jejjohnson/plumax/issues/20)) ([#62](https://github.com/jejjohnson/plumax/issues/62)) ([058df9e](https://github.com/jejjohnson/plumax/commit/058df9e9ba7bc7fcd32b041b82f104a624851163))
* **lagrangian/assimilation:** footprint units + clock, DFS control space, Hanna adapter, config (epic [#23](https://github.com/jejjohnson/plumax/issues/23)) ([#63](https://github.com/jejjohnson/plumax/issues/63)) ([69437e4](https://github.com/jejjohnson/plumax/commit/69437e42b09422fe866fbe6b258a8ec4512dde3e))
* **les_fvm:** boundary-condition docs, wind staggering, CFL guard, 4D-Var convergence (epic [#19](https://github.com/jejjohnson/plumax/issues/19)) ([#58](https://github.com/jejjohnson/plumax/issues/58)) ([b940a22](https://github.com/jejjohnson/plumax/commit/b940a2208ae209f5344856eda258dc6f526b842b))
* **les_fvm:** open-wall BC consistency — cell-Dirichlet inflow + periodic seams ([#61](https://github.com/jejjohnson/plumax/issues/61)) ([99ab0fb](https://github.com/jejjohnson/plumax/commit/99ab0fbf7c26b83b2f2bbb959b94c97d10a0909f))
* **radtran/matched_filter/hapi_lut:** retrieval-stack robustness (epic [#22](https://github.com/jejjohnson/plumax/issues/22)) ([#66](https://github.com/jejjohnson/plumax/issues/66)) ([fe569c5](https://github.com/jejjohnson/plumax/commit/fe569c5bfbc75fc919f403ee3c9aa4cc029b35ea))

## Changelog
