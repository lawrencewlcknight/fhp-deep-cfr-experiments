# Author-configured SD-CFR port

The `steinberger_fhp*` modules adapt neural-network, traversal, replay and
optimization conventions from Eric Steinberger's released Deep-CFR and PokerRL
implementations. They preserve the existing thesis FHP game through a new
OpenSpiel input adapter. The original source revisions are:

- Deep-CFR: `2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5`,
  <https://github.com/EricSteinberger/Deep-CFR>.
- PokerRL: `e02ea667061b96912e424231da071b6f20a262f7`,
  <https://github.com/EricSteinberger/PokerRL>.

Historical Adam re-expresses the PyTorch 0.4.1 update equations, including the
placement of epsilon relative to bias correction; modern PyTorch executes the
new port. This does not require installing the obsolete runtime.

The author's release used an unpinned PokerRL dependency. These source pins
identify the inspected specification; they do not establish the exact dependency
version used to produce the paper's numerical results.

## MIT license for adapted Deep-CFR and PokerRL code

Copyright (c) 2019 Eric Steinberger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
