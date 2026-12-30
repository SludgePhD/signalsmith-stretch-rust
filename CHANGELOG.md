# Changelog

## v0.1.1

- Avoid unconditional use of `mul_add`, since it is very slow on x86-64.
- Add an additional `Config` constructor to match the C++ library.

## v0.1.0

Initial release, tracking 1.3.0 upstream.
