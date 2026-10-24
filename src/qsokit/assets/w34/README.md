# qsokit/assets/w34

Packaged inputs for unWISE W3/W4 forced photometry. The measurement code
reads these files; it does not download them.

## Files

| file | sha256 | what it is |
|---|---|---|
| `core_pooled_w4.npy` | `6dd4977a83224e2eb027097b716717c47e658748ed120c179f6e9af37127a866` | W4 pooled empirical PSF core |
| `core_pooled_w4.json` | `ce08b7c75473198ef59c118e0c17a4cecb0c729b9135770afe68796d443e3091` | core bookkeeping (stamp count, encircled-energy normalisation) |
| `w4_transfer_k.json` | `3a0ff43e715a4b96fe6b9dbd71a9405276305b574276747d490517f6a09c35eb` | K_W4 and its status |
| `psf_model_w3.fits` | `bf39449b91233173f051ce4cc5aa2220740f809d58d6a637ee1365633bb949f1` | unwise_psf W3 model |
| `psf_model_w4.fits` | `8161020dfca6dde22644bb3f0298b78110b6819918bfab12ebf6af6525a954f1` | unwise_psf W4 model |
| `allsky-atlas.fits` | `dcc8d57d9f40ff27ce141e101631b19c9870c694ce1e816e9edc1059e66d089f` | unWISE coadd atlas (tile centres) |

The W4 core and its bookkeeping were built by pooling unWISE W4 cutouts of
an SDSS/DESI quasar sample. `allsky-atlas.fits` is the public unWISE allwise
full-depth coadd atlas (Meisner, Lang, Schlafly) distributed from NERSC.

K_W4 in `w4_transfer_k.json` is `0.9098448921610497` and
`sigma_K_shared_systematic` is `0.0029526838491061936`. It scales the core
fluxes onto AllWISE. `scientific_acceptance` is false: held-out tests T1–T3
passed, but the frozen A2/A3 injection tests did not. Treat W4 fluxes from
this kernel as provisional. The kernel and K were fit on that quasar sample;
they are not a general calibration for much fainter sources or a very
different sky. No W3 image-photometry K is packaged.

## unwise_psf license

`psf_model_w3.fits` and `psf_model_w4.fits` are from
[legacysurvey/unwise_psf](https://github.com/legacysurvey/unwise_psf).
Checked 2026-10-23 against
`https://raw.githubusercontent.com/legacysurvey/unwise_psf/master/LICENSE`.
That file is the BSD 3-clause license:

```
Copyright 2016, 2017, 2018, 2019 Aaron Meisner, Eddie Schlafly, Dustin Lang

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
