"""CLI entrypoint for conformation_grounding.run; forwards arguments unchanged."""
import runpy

if __name__ == "__main__":
    runpy.run_module("conformation_grounding.run", run_name="__main__")
