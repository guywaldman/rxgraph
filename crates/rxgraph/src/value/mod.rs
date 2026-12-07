use std::result::Result;
use std::sync::Arc;

use serde_json::{Map as JsonMap, Number as JsonNumber, Value as Json};

/// Runtime value used by columnar payloads and traversal state.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Null value.
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed integer value.
    I64(i64),
    /// Unsigned integer value.
    U64(u64),
    /// Floating point value.
    F64(f64),
    /// Shared string value.
    Str(Arc<str>),
    /// Ordered value list.
    List(Vec<Value>),
    /// Ordered named struct fields.
    Struct(Vec<(String, Value)>),
}

impl Value {
    /// Converts the value to JSON for callers that need a loosely typed value.
    pub fn to_value(&self) -> Json {
        match self {
            Self::Null => Json::Null,
            Self::Bool(value) => Json::Bool(*value),
            Self::I64(value) => Json::Number(JsonNumber::from(*value)),
            Self::U64(value) => Json::Number(JsonNumber::from(*value)),
            Self::F64(value) => JsonNumber::from_f64(*value)
                .map(Json::Number)
                .unwrap_or(Json::Null),
            Self::Str(value) => Json::String(value.to_string()),
            Self::List(values) => Json::Array(values.iter().map(Value::to_value).collect()),
            Self::Struct(fields) => Json::Object(
                fields
                    .iter()
                    .map(|(name, value)| (name.clone(), value.to_value()))
                    .collect::<JsonMap<_, _>>(),
            ),
        }
    }

    pub fn as_list(&self) -> Result<Option<&[Value]>, crate::GraphError> {
        match self {
            Self::Null => Ok(None),
            Self::List(values) => Ok(Some(values)),
            other => Err(crate::GraphError::message(format!(
                "expected list, got {other:?}"
            ))),
        }
    }

    pub fn into_list(self) -> Result<Option<Vec<Value>>, crate::GraphError> {
        match self {
            Self::Null => Ok(None),
            Self::List(values) => Ok(Some(values)),
            other => Err(crate::GraphError::message(format!(
                "expected list, got {other:?}"
            ))),
        }
    }

    pub fn as_struct(&self) -> Result<Option<&[(String, Value)]>, crate::GraphError> {
        match self {
            Self::Null => Ok(None),
            Self::Struct(fields) => Ok(Some(fields)),
            other => Err(crate::GraphError::message(format!(
                "expected struct, got {other:?}"
            ))),
        }
    }

    pub fn into_struct(self) -> Result<Option<Vec<(String, Value)>>, crate::GraphError> {
        match self {
            Self::Null => Ok(None),
            Self::Struct(fields) => Ok(Some(fields)),
            other => Err(crate::GraphError::message(format!(
                "expected struct, got {other:?}"
            ))),
        }
    }
}

pub(crate) mod arrow_value;

/// Named state carried by a path.
pub type StateRow = Vec<(String, Value)>;
