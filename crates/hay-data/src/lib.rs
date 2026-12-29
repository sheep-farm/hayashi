//! Neutral tabular data and formula types for Hayashi.
//!
//! This crate deliberately has no dependency on the Greeners econometrics
//! facade. It mirrors the small `DataFrame`, `Column` and `Formula` surface
//! used by the interpreter so plugins and core can exchange tables without
//! leaking estimator types. The data layer originated from Greeners'
//! MIT-licensed `greeners-core` types and is maintained here independently.

mod bspline;
mod column;
mod dataframe;
mod formula;
mod predicate;

use thiserror::Error;

pub use bspline::BSplineBasis;
pub use column::{CategoricalColumn, Column, DataType};
pub use dataframe::{ColumnType, DataFrame, DataFrameBuilder, TypeInferenceConfig};
pub use formula::Formula;
pub use predicate::{DsvRow, RowPredicate};

/// Error types for neutral Hayashi data structures.
#[derive(Error, Debug, Clone)]
pub enum DataError {
    #[error("Dimension mismatch: {0}")]
    ShapeMismatch(String),
    #[error("Singular matrix encountered. The matrix cannot be inverted.")]
    SingularMatrix,
    #[error("Statistical distribution error (optimization/initialization failed)")]
    OptimizationFailed,
    #[error("Formula parsing error: {0}")]
    FormulaError(String),
    #[error("Variable not found in data: {0}")]
    VariableNotFound(String),
    #[error("Invalid operation: {0}")]
    InvalidOperation(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataframe_builder_and_formula_surface() {
        let df = DataFrame::builder()
            .add_column("x", vec![1.0, 2.0, 3.0])
            .add_int("id", vec![10, 20, 30])
            .add_string("g", vec!["a".into(), "b".into(), "a".into()])
            .build()
            .expect("build dataframe");
        assert_eq!(df.n_rows(), 3);
        assert_eq!(df.column_names(), vec!["x", "id", "g"]);
        assert_eq!(df.get("x").unwrap().to_vec(), vec![1.0, 2.0, 3.0]);

        let formula = Formula::parse("y ~ x + id - 1").expect("parse formula");
        assert_eq!(formula.dependent, "y");
        assert_eq!(formula.independents, vec!["x", "id"]);
        assert!(!formula.intercept);
    }
}
