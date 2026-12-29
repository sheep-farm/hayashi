//! Temporary bridge from neutral `hay-data` types to Greeners types.
//!
//! Used only by legacy estimator paths that still live in the core until they
//! are migrated to the in-process plugin API. New code must not depend on this
//! module; once the last legacy estimator is migrated it can be deleted.

use hay_data::{DataFrame as HayDataFrame, Formula as HayFormula};
use indexmap::IndexMap;

pub(crate) fn to_greeners_df(df: &HayDataFrame) -> Result<greeners::DataFrame, String> {
    let mut columns: IndexMap<String, greeners::Column> = IndexMap::new();
    for name in df.column_names() {
        let column = df.get_column(&name).map_err(|error| error.to_string())?;
        let converted = match column {
            hay_data::Column::Float(values) => greeners::Column::Float(values.clone()),
            hay_data::Column::Int(values) => greeners::Column::Int(values.clone()),
            hay_data::Column::Bool(values) => greeners::Column::Bool(values.clone()),
            hay_data::Column::String(values) => greeners::Column::String(values.clone()),
            hay_data::Column::DateTime(values) => greeners::Column::DateTime(values.clone()),
            hay_data::Column::Categorical(categorical) => {
                greeners::Column::Categorical(greeners::column::CategoricalColumn::from_codes(
                    categorical.levels.clone(),
                    categorical.codes.clone(),
                ))
            }
        };
        columns.insert(name, converted);
    }
    greeners::DataFrame::from_columns(columns).map_err(|error| error.to_string())
}

pub(crate) fn to_greeners_formula(formula: &HayFormula) -> greeners::Formula {
    greeners::Formula {
        dependent: formula.dependent.clone(),
        independents: formula.independents.clone(),
        intercept: formula.intercept,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_converts_dataframe_and_formula() {
        let df = HayDataFrame::builder()
            .add_column("x", vec![1.0, 2.0, 3.0])
            .add_int("id", vec![1, 2, 3])
            .add_bool("flag", vec![true, false, true])
            .add_string("label", vec!["a".into(), "b".into(), "c".into()])
            .build()
            .expect("build hay-data frame");
        let converted = to_greeners_df(&df).expect("convert to greeners");
        assert_eq!(converted.n_rows(), 3);
        assert_eq!(
            converted.get("x").expect("x column").to_vec(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            converted.get_string("label").expect("label"),
            vec!["a", "b", "c"]
        );

        let formula = HayFormula {
            dependent: "y".into(),
            independents: vec!["x".into(), "id".into()],
            intercept: true,
        };
        let converted_formula = to_greeners_formula(&formula);
        assert_eq!(converted_formula.dependent, "y");
        assert_eq!(converted_formula.independents, vec!["x", "id"]);
        assert!(converted_formula.intercept);
    }
}
