"""Remote stores: run directories on another machine, pulled into the local store.

`transport` says where a remote is and how to reach it, `agent` is the small
program that runs there, and `pull` applies what it sends. docs/remote.md
describes the design and the rules it keeps.
"""
