//! Headless script runner for Hayashi.
//!
//! This binary runs a `.hay` script and exits. It has no REPL, no DAP, no
//! network/update/package commands, and no interactive features. It is meant
//! for SaaS/CI/benchmark deployments where only `hay <script>` is needed.

use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        eprintln!("Usage: hay-run <script.hay>");
        process::exit(if args.len() < 2 { 1 } else { 0 });
    }

    let path = &args[1];
    if path == "-" {
        run_stdin();
    } else {
        run_file(path);
    }
}

fn register_first_party_plugins(interp: &mut hayashi_lang::Interpreter) {
    let extension = std::sync::Arc::new(hay_econ::EconExtension::new());
    if let Err(error) = interp.register_extension(extension) {
        eprintln!("warning: failed to register extension 'hay-econ': {error}");
    }
    if let Err(error) =
        interp.register_plugin("greeners", Box::new(hay_greeners::GreenersPlugin::new()))
    {
        eprintln!("warning: failed to register plugin 'greeners': {error}");
    }
    if let Err(error) =
        interp.register_plugin("frenchrs", Box::new(hay_frenchrs::FrenchrsPlugin::new()))
    {
        eprintln!("warning: failed to register plugin 'frenchrs': {error}");
    }
    if let Err(error) = interp.register_plugin("ml", Box::new(hay_ml::MlPlugin::new())) {
        eprintln!("warning: failed to register plugin 'ml': {error}");
    }
    if let Err(error) = interp.register_plugin("optim", Box::new(hay_optim::OptimPlugin::new())) {
        eprintln!("warning: failed to register plugin 'optim': {error}");
    }
    if let Err(error) = interp.register_plugin("graph", Box::new(hay_graphs::GraphPlugin::new())) {
        eprintln!("warning: failed to register plugin 'graph': {error}");
    }
    if let Err(error) = interp.register_plugin("geo", Box::new(hay_geo::GeoPlugin::new())) {
        eprintln!("warning: failed to register plugin 'geo': {error}");
    }
    if let Err(error) = interp.register_plugin("num", Box::new(hay_num::NumPlugin::new())) {
        eprintln!("warning: failed to register plugin 'num': {error}");
    }
}

fn run_file(path: &str) {
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("hay-run: cannot read '{path}': {e}");
            process::exit(1);
        }
    };

    let mut interp = hayashi_lang::Interpreter::new();
    interp.load_plugins();
    register_first_party_plugins(&mut interp);

    let p = std::path::Path::new(path);
    if let Err(e) = hayashi_lang::lang::run_source_with_path(&src, &mut interp, Some(p)) {
        eprintln!("error: {e}");
        process::exit(1);
    }
}

fn run_stdin() {
    use std::io::Read;

    let mut src = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut src) {
        eprintln!("hay-run: failed to read stdin: {e}");
        process::exit(1);
    }

    let mut interp = hayashi_lang::Interpreter::new();
    interp.load_plugins();
    register_first_party_plugins(&mut interp);

    if let Err(e) = hayashi_lang::lang::run_source(&src, &mut interp) {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
