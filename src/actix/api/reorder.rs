// src/actix/api/reorder.rs

use actix_web::{post, web, Responder};
use actix_web_validator::{Json, Path, Query};
use serde::Deserialize;
use validator::Validate;

use crate::actix::api::CollectionPath;
use crate::actix::api::update_api::UpdateParam;
use collection::operations::point_ops::PointOperations;

use storage::dispatcher::Dispatcher;
use storage::content_manager::errors::StorageError;

use common::types::PointOffsetType;
use crate::actix::auth::ActixAccess;
use crate::actix::helpers::{process_response, process_response_error};
use crate::common::inference::InferenceToken;
use tokio::time::Instant;
use collection::operations::verification::VerificationPass;

use serde::de::{self, Deserializer};
use std::num::ParseIntError;

/// "0x1234abcd" 같은 hex string을 usize로 파싱하는 함수
pub fn parse_hex_usize<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    let s: String = Deserialize::deserialize(deserializer)?;
    usize::from_str_radix(s.trim_start_matches("0x"), 16).map_err(de::Error::custom)
}

#[derive(Deserialize, Validate)]
pub struct ReorderRequest {
	#[serde(deserialize_with = "parse_hex_usize")]
    pub base_a: usize,
	#[serde(deserialize_with = "parse_hex_usize")]
    pub index_a: usize,
	#[serde(deserialize_with = "parse_hex_usize")]
    pub base_b: usize,
	#[serde(deserialize_with = "parse_hex_usize")]
    pub index_b: usize,
}

#[derive(Deserialize)]
pub struct ReorderPath {
    pub name: String,
    pub segment_id: String,
}

#[post("/collections/{name}/segments/reorder")] 
pub async fn reorder_segment( 
    dispatcher: web::Data<Dispatcher>,
    path: web::Path<CollectionPath>,
    _params: Query<UpdateParam>,
    ActixAccess(access): ActixAccess,
    _token: InferenceToken,
    Json(req): Json<ReorderRequest>,
) -> impl Responder {
    let timing = Instant::now();
    let coll_name = path.into_inner().name;

    let pass = VerificationPass::new();

    let result = dispatcher
        .reorder_points_by_addr(
            &access,
            &pass,
            &coll_name,
            req.base_a,
            req.index_a,
            req.base_b,
            req.index_b,
        )
        .await;

    process_response(result, timing, None)
}
#[post("/collections/{name}/segments/rebuild_graphs")]
pub async fn rebuild_all_graphs(
    dispatcher: web::Data<Dispatcher>,
    path: web::Path<CollectionPath>,
    ActixAccess(access): ActixAccess,
    _token: InferenceToken,
) -> impl Responder {
    let timing = Instant::now();
    let coll_name = path.into_inner().name;
    let pass = VerificationPass::new();

    let result = dispatcher
        .rebuild_all_graphs(&access, &pass, &coll_name)
        .await;

    process_response(result, timing, None)
}
pub fn config_reorder_api(cfg: &mut web::ServiceConfig) {
    cfg.service(reorder_segment);
    cfg.service(rebuild_all_graphs);
}