# Changelog

## [0.23.0](https://github.com/guywaldman/rxgraph/compare/v0.22.0...v0.23.0) (2026-12-13)


### Features

* simplify graph traversal and visualization APIs ([#62](https://github.com/guywaldman/rxgraph/issues/62)) ([8243605](https://github.com/guywaldman/rxgraph/commit/8243605237841a135fa7b0e9ba5e87ee7a0be339))

## [0.22.0](https://github.com/guywaldman/rxgraph/compare/v0.21.0...v0.22.0) (2026-12-13)


### Features

* improve graph performance and simplify Rust APIs ([#60](https://github.com/guywaldman/rxgraph/issues/60)) ([c44970f](https://github.com/guywaldman/rxgraph/commit/c44970f91c8943e0554c5405d79b761d276fc672))

## [0.21.0](https://github.com/guywaldman/rxgraph/compare/v0.20.0...v0.21.0) (2026-12-09)


### Features

* improve graph construction and stateful traversal ([#58](https://github.com/guywaldman/rxgraph/issues/58)) ([dc25243](https://github.com/guywaldman/rxgraph/commit/dc25243ad02cfda858b5ecf6000edab1236b76c0))

## [0.20.0](https://github.com/guywaldman/rxgraph/compare/v0.19.0...v0.20.0) (2026-12-08)


### Features

* dramatically simplify graph APIs and benchmark against Petgraph ([#56](https://github.com/guywaldman/rxgraph/issues/56)) ([9c3fa5a](https://github.com/guywaldman/rxgraph/commit/9c3fa5ac1e92afcf4159ec54097ec476a4f76adf))

## [0.19.0](https://github.com/guywaldman/rxgraph/compare/v0.18.1...v0.19.0) (2026-12-06)


### Features

* simplify graph construction and search APIs ([#54](https://github.com/guywaldman/rxgraph/issues/54)) ([3eab68e](https://github.com/guywaldman/rxgraph/commit/3eab68e0eb55d5bd701f3104739ae12336eba34c))

## [0.18.1](https://github.com/guywaldman/rxgraph/compare/v0.18.0...v0.18.1) (2026-11-23)


### Performance Improvements

* reduce native search latency and traversal memory ([#52](https://github.com/guywaldman/rxgraph/issues/52)) ([cb85586](https://github.com/guywaldman/rxgraph/commit/cb855861ca9627d5b9c6473a00e650419fb78097))

## [0.18.0](https://github.com/guywaldman/rxgraph/compare/v0.17.0...v0.18.0) (2026-11-23)


### Features

* add optional search timeouts ([#50](https://github.com/guywaldman/rxgraph/issues/50)) ([eba786b](https://github.com/guywaldman/rxgraph/commit/eba786b7a0aa61617926592fa12b366070b0cf2c))


### Bug Fixes

* **release:** sync the benchmark plugin lockfile ([53660b5](https://github.com/guywaldman/rxgraph/commit/53660b55c241eef382a31844d625bc22139016d0))

## [0.17.0](https://github.com/guywaldman/rxgraph/compare/v0.16.0...v0.17.0) (2026-11-08)


### Features

* add Arrow payload presence checks ([#48](https://github.com/guywaldman/rxgraph/issues/48)) ([2665143](https://github.com/guywaldman/rxgraph/commit/2665143fb12f0de524b58e1c0000924edb169875))

## [0.16.0](https://github.com/guywaldman/rxgraph/compare/v0.15.0...v0.16.0) (2026-11-08)


### Features

* cache graph-derived data for native kernels ([#46](https://github.com/guywaldman/rxgraph/issues/46)) ([612f473](https://github.com/guywaldman/rxgraph/commit/612f473382275e9f92cc380fd7df71ef1fbffb79))

## [0.15.0](https://github.com/guywaldman/rxgraph/compare/v0.14.0...v0.15.0) (2026-11-08)


### ⚠ BREAKING CHANGES

* add reusable reachability indexes ([#44](https://github.com/guywaldman/rxgraph/issues/44))

### Features

* add reusable reachability indexes ([#44](https://github.com/guywaldman/rxgraph/issues/44)) ([63d68c8](https://github.com/guywaldman/rxgraph/commit/63d68c88a83b97a0b78ea3968df1b34b2a730262))

## [0.14.0](https://github.com/guywaldman/rxgraph/compare/v0.13.0...v0.14.0) (2026-11-08)


### Features

* add target-aware native search optimizations ([#42](https://github.com/guywaldman/rxgraph/issues/42)) ([7e69c59](https://github.com/guywaldman/rxgraph/commit/7e69c59d9a5742dfb9e55058207b29cdb5584303))

## [0.13.0](https://github.com/guywaldman/rxgraph/compare/v0.12.1...v0.13.0) (2026-11-03)


### Features

* add multi-source ancestors and descendants queries ([#40](https://github.com/guywaldman/rxgraph/issues/40)) ([fb3813e](https://github.com/guywaldman/rxgraph/commit/fb3813ebfd7521af9741f50315d0f8e232c17d14))

## [0.12.1](https://github.com/guywaldman/rxgraph/compare/v0.12.0...v0.12.1) (2026-10-07)


### Bug Fixes

* support Polars 1.40.1 and 2.x ([#38](https://github.com/guywaldman/rxgraph/issues/38)) ([d51a891](https://github.com/guywaldman/rxgraph/commit/d51a891bb7702937ad8fe973865fc700e37ef5e5))

## [0.12.0](https://github.com/guywaldman/rxgraph/compare/v0.11.0...v0.12.0) (2026-09-15)


### Features

* Add native search streaming and optimize traversal storage ([32083fe](https://github.com/guywaldman/rxgraph/commit/32083fe87e701d45e9a15704f69d830eef9a4a1f))

## [0.11.0](https://github.com/guywaldman/rxgraph/compare/v0.10.0...v0.11.0) (2026-07-10)


### Features

* optimize stateful traversal ([#34](https://github.com/guywaldman/rxgraph/issues/34)) ([7a67acf](https://github.com/guywaldman/rxgraph/commit/7a67acf243450b202b65bc601f530087230ded13))

## [0.10.0](https://github.com/guywaldman/rxgraph/compare/v0.9.0...v0.10.0) (2026-06-23)


### Features

* expose `max_visits_per_node` in Python bindings ([78e08f6](https://github.com/guywaldman/rxgraph/commit/78e08f60b28c64164071157c8a149e55a297fdf7))

## [0.9.0](https://github.com/guywaldman/rxgraph/compare/v0.8.0...v0.9.0) (2026-06-16)


### Features

* add support for compound fields in typed kernel ([f2c02c2](https://github.com/guywaldman/rxgraph/commit/f2c02c27b2ee150df2657b75bdb4f4adeecf2846))
* **rxgraph:** add file-backed native traversal kernels ([b51a19d](https://github.com/guywaldman/rxgraph/commit/b51a19d54711bb3ebf2d96c6d3cf1018a4ba54b5))

## [0.8.0](https://github.com/guywaldman/rxgraph/compare/v0.7.0...v0.8.0) (2026-06-15)


### Features

* (expriment) introduce a typed Rust kernel ([6714b7a](https://github.com/guywaldman/rxgraph/commit/6714b7ad55cfc0dfd3b506603932b22195df9a8b))

## [0.7.0](https://github.com/guywaldman/rxgraph/compare/v0.6.1...v0.7.0) (2026-06-14)


### Features

* add support for a native Rust kernel ([226cd66](https://github.com/guywaldman/rxgraph/commit/226cd66ed417364ef0abad18fd46d6b9b44cfa02))

## [0.6.1](https://github.com/guywaldman/rxgraph/compare/v0.6.0...v0.6.1) (2026-06-07)


### Bug Fixes

* publish single Rust crate with Py03 bindings behind a FF ([dc39173](https://github.com/guywaldman/rxgraph/commit/dc391732adcb85753c682304995d82a0a8265d05))

## [0.6.0](https://github.com/guywaldman/rxgraph/compare/v0.5.0...v0.6.0) (2026-06-06)


### Features

* improve ergonomics and setup of custom Rust kernels ([#27](https://github.com/guywaldman/rxgraph/issues/27)) ([dcfb52c](https://github.com/guywaldman/rxgraph/commit/dcfb52c16276958825ba9047c239cb465bce703f))

## [0.5.0](https://github.com/guywaldman/rxgraph/compare/v0.4.0...v0.5.0) (2026-06-06)


### Features

* add support for writing Rust search kernel plugin ([#25](https://github.com/guywaldman/rxgraph/issues/25)) ([dba4e19](https://github.com/guywaldman/rxgraph/commit/dba4e1997bb817e50a74bb895f1f8367fb82f880))

## [0.4.0](https://github.com/guywaldman/rxgraph/compare/v0.3.1...v0.4.0) (2026-06-05)


### Features

* add support for list argmin/argmax ops ([8841fae](https://github.com/guywaldman/rxgraph/commit/8841fae50e2cab41833d4d6f26d72bf0c203d835))

## [0.3.1](https://github.com/guywaldman/rxgraph/compare/v0.3.0...v0.3.1) (2026-06-04)


### Performance Improvements

* split topology storage, reduce allocations, short-circuit boolean ops, optimize u64 queries ([#22](https://github.com/guywaldman/rxgraph/issues/22)) ([f50dcfa](https://github.com/guywaldman/rxgraph/commit/f50dcfa6eaa5bc83fbef634a2c9c3d985a300d36))

## [0.3.0](https://github.com/guywaldman/rxgraph/compare/v0.2.0...v0.3.0) (2026-06-02)


### Features

* heavily optimize/cap RSS & introduce `from_lazy` ([#19](https://github.com/guywaldman/rxgraph/issues/19)) ([9ae9536](https://github.com/guywaldman/rxgraph/commit/9ae95362d1b6024ac47ed79c737619d354f861bc))
* introduce support for optionally reporting on progress ([#21](https://github.com/guywaldman/rxgraph/issues/21)) ([9dbd5f3](https://github.com/guywaldman/rxgraph/commit/9dbd5f3f6e92bd1b43be663f3c3265fcfa339079))

## [0.2.0](https://github.com/guywaldman/rxgraph/compare/v0.1.0...v0.2.0) (2026-06-01)


### Features

* add support for list and struct operations ([#13](https://github.com/guywaldman/rxgraph/issues/13)) ([5b33577](https://github.com/guywaldman/rxgraph/commit/5b335772054d3aae777bedc37efd809209d5e714))
* extend DSL support ([#17](https://github.com/guywaldman/rxgraph/issues/17)) ([07ecdbe](https://github.com/guywaldman/rxgraph/commit/07ecdbe4dbeedd87cbac6c87f1edfadf8da21461))


### Bug Fixes

* **ci:** actually migrate crates.io publishing off TP ([dea883f](https://github.com/guywaldman/rxgraph/commit/dea883f8f73c021e4a75c7011425235f823ef068))
* **ci:** allow release-please to inherit secrets ([02ec449](https://github.com/guywaldman/rxgraph/commit/02ec4498d597fe36669aa4f1427b77ddec4aec0c))
* **ci:** attempt to resolve publishing & secret retrieval ([fb12050](https://github.com/guywaldman/rxgraph/commit/fb12050bc676917c00a894bb2997c4eab6996443))
* **ci:** explicitly set token in Cargo publish job ([999c281](https://github.com/guywaldman/rxgraph/commit/999c28163555e5d9e1216deb3e044f832a67c876))
* **ci:** fix release pipeline trigger ([85c3978](https://github.com/guywaldman/rxgraph/commit/85c397824cab0980f4a41485059e99bef342c3dd))
* **ci:** fix release-please ([d3c9253](https://github.com/guywaldman/rxgraph/commit/d3c9253961e44daef16b92fc8e5fd08c9b44edba))
* **ci:** migrate off PT for PyPI publishing ([5a80963](https://github.com/guywaldman/rxgraph/commit/5a809636040740625d2f1b0d58ff4b2ffba0a718))
* **ci:** publish Rust crate with token ([3432494](https://github.com/guywaldman/rxgraph/commit/3432494b8231a966bfd77f5bfd26000b57f6b41b))
* **ci:** release from repository root ([#3](https://github.com/guywaldman/rxgraph/issues/3)) ([01b14c0](https://github.com/guywaldman/rxgraph/commit/01b14c093b36e37b3efbe5c7257b7d5e61370463))

## [0.1.0](https://github.com/guywaldman/rxgraph/compare/v0.0.14...v0.1.0) (2026-06-01)


### Features

* add support for list and struct operations ([#13](https://github.com/guywaldman/rxgraph/issues/13)) ([5b33577](https://github.com/guywaldman/rxgraph/commit/5b335772054d3aae777bedc37efd809209d5e714))

## [0.0.14](https://github.com/guywaldman/rxgraph/compare/v0.0.13...v0.0.14) (2026-05-31)


### Bug Fixes

* **ci:** allow release-please to inherit secrets ([02ec449](https://github.com/guywaldman/rxgraph/commit/02ec4498d597fe36669aa4f1427b77ddec4aec0c))

## [0.0.13](https://github.com/guywaldman/rxgraph/compare/v0.0.12...v0.0.13) (2026-05-31)


### Bug Fixes

* **ci:** explicitly set token in Cargo publish job ([999c281](https://github.com/guywaldman/rxgraph/commit/999c28163555e5d9e1216deb3e044f832a67c876))

## [0.0.12](https://github.com/guywaldman/rxgraph/compare/v0.0.11...v0.0.12) (2026-05-31)


### Bug Fixes

* **ci:** attempt to resolve publishing & secret retrieval ([fb12050](https://github.com/guywaldman/rxgraph/commit/fb12050bc676917c00a894bb2997c4eab6996443))

## [0.0.11](https://github.com/guywaldman/rxgraph/compare/v0.0.10...v0.0.11) (2026-05-31)


### Bug Fixes

* **ci:** migrate off PT for PyPI publishing ([5a80963](https://github.com/guywaldman/rxgraph/commit/5a809636040740625d2f1b0d58ff4b2ffba0a718))

## [0.0.10](https://github.com/guywaldman/rxgraph/compare/v0.0.9...v0.0.10) (2026-05-31)


### Bug Fixes

* **ci:** actually migrate crates.io publishing off TP ([dea883f](https://github.com/guywaldman/rxgraph/commit/dea883f8f73c021e4a75c7011425235f823ef068))

## [0.0.9](https://github.com/guywaldman/rxgraph/compare/v0.0.8...v0.0.9) (2026-05-31)


### Bug Fixes

* **ci:** publish Rust crate with token ([3432494](https://github.com/guywaldman/rxgraph/commit/3432494b8231a966bfd77f5bfd26000b57f6b41b))

## [0.0.8](https://github.com/guywaldman/rxgraph/compare/v0.0.7...v0.0.8) (2026-05-31)


### Bug Fixes

* **ci:** fix release pipeline trigger ([85c3978](https://github.com/guywaldman/rxgraph/commit/85c397824cab0980f4a41485059e99bef342c3dd))

## [0.0.7](https://github.com/guywaldman/rxgraph/compare/v0.0.6...v0.0.7) (2026-05-31)


### Bug Fixes

* **ci:** fix release-please ([d3c9253](https://github.com/guywaldman/rxgraph/commit/d3c9253961e44daef16b92fc8e5fd08c9b44edba))
* **ci:** release from repository root ([#3](https://github.com/guywaldman/rxgraph/issues/3)) ([01b14c0](https://github.com/guywaldman/rxgraph/commit/01b14c093b36e37b3efbe5c7257b7d5e61370463))

## Changelog

Release notes are managed by
[release-please](https://github.com/googleapis/release-please).
