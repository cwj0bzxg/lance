// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Build a single graph over the final storage positions of one IVF partition.

use arrow_array::{
    cast::AsArray,
    types::{Float32Type, UInt8Type},
};
use diskann::graph::pipnn;
use diskann_utils::views::rowmajor;
use diskann_vector::distance::Metric;
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;

use super::{HNSW, builder::HnswBuildParams};
use crate::vector::{canonical::array_to_f32_vec, storage::VectorStore};

pub(super) fn build(storage: &impl VectorStore, params: HnswBuildParams) -> Result<HNSW> {
    let metric = match storage.distance_type() {
        DistanceType::L2 | DistanceType::Hamming => Metric::L2,
        DistanceType::Dot => Metric::InnerProduct,
        DistanceType::Cosine => Metric::Cosine,
    };
    let n = storage.len();
    log::debug!(
        "Building PiPNN graph: rows={n}, metric={metric:?}, m={}",
        params.m
    );
    let degree = (2 * params.m)
        .min(n - 1)
        .try_into()
        .map_err(|_| Error::invalid_input("PiPNN requires a positive degree"))?;
    // A small delta can fit in a single leaf. The default two candidates
    // per leaf would leave those graphs with too few edges.
    let mut config = pipnn::Config::builder(degree).seed(42);
    if n <= 512 {
        config = config.leaf_k(degree);
    }
    let config = config
        .build()
        .map_err(|e| Error::invalid_input(e.to_string()))?;
    let values = storage.pipnn_values()?;
    let edges = if let Some(codes) = values.as_primitive_opt::<UInt8Type>() {
        graph(codes.values(), n, metric, &config)?
    } else if let Some(floats) = values.as_primitive_opt::<Float32Type>() {
        graph(floats.values(), n, metric, &config)?
    } else {
        graph(&array_to_f32_vec(values.as_ref())?, n, metric, &config)?
    };
    drop(values);
    HNSW::from_level0_adjacency(storage, params, 0, &edges)
}

fn graph<T: pipnn::Element>(
    values: &[T],
    rows: usize,
    metric: Metric,
    config: &pipnn::Config,
) -> Result<Vec<Vec<u32>>> {
    let data = rowmajor::Ref::try_from_data(values, rows, values.len() / rows).map_err(|_| {
        Error::index(format!(
            "Invalid PiPNN input: {} values for {rows} rows",
            values.len()
        ))
    })?;
    let graph = pipnn::build_graph(&pipnn::Rows::new(data, metric), config)
        .map_err(|e| Error::index(format!("PiPNN build failed for {rows} rows: {e}")))?;
    Ok(graph.into_iter().map(Vec::from).collect())
}
