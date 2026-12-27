# Dictation for sw8shop

Turns speech into text in an agent's message box, and lets you call agents. The models run on your own computer.

It is an official addon of [sw8shop](https://github.com/sw8shop/sw8shop), which runs a team of AI agents in a project folder, and it belongs to that project.
[Its page in the docs](https://sw8shop.com/docs/addons/dictation/) says how to use it.

## Build and test

You need a Mac with Apple silicon and macOS 15 or later, or Windows on x64, and Rust. The speech model needs CMake and,
on a Mac, MLX. The setup of sw8shop downloads both, so build Dictation inside a clone of sw8shop, where this repository
is the submodule `addons/dictation`. On a Mac:

```sh
git clone --recurse-submodules https://github.com/sw8shop/sw8shop && cd sw8shop
./scripts/setup.sh
export CMAKE="$PWD/.tools/cmake/bin/cmake" DYLD_FALLBACK_LIBRARY_PATH="$PWD/.tools/mlx/lib:/usr/local/lib:/usr/lib"
cd addons/dictation && cargo test
```

"Build from source" in the README there says how to pack one addon. That also builds the voice in [`voice/`](voice/).

[`package/`](package/) holds the manifest and the licences of the parts made by others, [`src/`](src/) the program.
[`notes/prompts/`](notes/prompts/) holds the built-in prompts.

## Licence

[MITNC-1.0](LICENSE), also called MIT + NO CLAUDE. The parts made by others keep their own licences, see [package/LICENSES.txt](package/LICENSES.txt).
