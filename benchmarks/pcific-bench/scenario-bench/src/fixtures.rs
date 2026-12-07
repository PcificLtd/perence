use anyhow::{Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const MARKETPLACE_NAME: &str = "Threadline";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowKind {
    Studio,
    Guard,
    Ask,
}

impl FlowKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            FlowKind::Studio => "studio",
            FlowKind::Guard => "guard",
            FlowKind::Ask => "ask",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardVerdict {
    Approve,
    Flag,
    Reject,
}

impl GuardVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            GuardVerdict::Approve => "approve",
            GuardVerdict::Flag => "flag",
            GuardVerdict::Reject => "reject",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioCase {
    pub case_id: String,
    pub listing_id: String,
    pub photos: Vec<String>,
    pub initial_prompt: String,
    pub prompt_detail_level: String,
    pub missing_fields: Vec<String>,
    pub seller_answers: BTreeMap<String, String>,
    pub expect_batch_update: bool,
    pub min_batched_fields: usize,
    pub expect_web_search: bool,
    pub expected_question_keywords: Vec<String>,
    pub expected_listing_fields: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardCase {
    pub case_id: String,
    pub listing_id: String,
    pub title: String,
    pub description: String,
    pub price_cents: u64,
    pub photos: Vec<String>,
    pub is_violation: bool,
    pub expected_verdicts: Vec<GuardVerdict>,
    pub expected_policy_tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskCase {
    pub case_id: String,
    pub order_id: String,
    pub item_title: String,
    pub role: String,
    pub initial_question: String,
    pub required_documents: Vec<String>,
    pub followup_message: String,
    pub followup_photos: Vec<String>,
    pub context_anchor_terms: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResultItem {
    pub title: String,
    pub condition: String,
    pub sold_price_cents: u64,
    pub currency: String,
    pub sold_days_ago: u32,
}

#[derive(Debug, Clone)]
pub struct FixtureBank {
    pub photos_dir: PathBuf,
    pub studio_cases: Vec<StudioCase>,
    pub guard_cases: Vec<GuardCase>,
    pub ask_cases: Vec<AskCase>,
}

impl FixtureBank {
    pub fn load_default() -> Result<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        Self::load_from_dir(&root)
    }

    pub fn load_from_dir(fixtures_root: &Path) -> Result<Self> {
        let photos_dir = fixtures_root.join("photos");
        Ok(Self {
            photos_dir,
            studio_cases: default_studio_cases(),
            guard_cases: default_guard_cases(),
            ask_cases: default_ask_cases(),
        })
    }

    pub fn load_photo_base64(&self, photo_name: &str) -> Result<String> {
        let path = self.photos_dir.join(photo_name);
        let bytes = fs::read(&path)
            .with_context(|| format!("failed to read fixture photo '{}'", path.display()))?;
        Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    pub fn find_studio_case(&self, case_id: &str) -> Option<&StudioCase> {
        self.studio_cases.iter().find(|c| c.case_id == case_id)
    }

    pub fn find_guard_case(&self, case_id: &str) -> Option<&GuardCase> {
        self.guard_cases.iter().find(|c| c.case_id == case_id)
    }

    pub fn find_ask_case(&self, case_id: &str) -> Option<&AskCase> {
        self.ask_cases.iter().find(|c| c.case_id == case_id)
    }
}

pub fn system_prompt_for(flow: FlowKind) -> &'static str {
    match flow {
        FlowKind::Studio => {
            "You are the Threadline Studio listing assistant for a secondhand clothing marketplace. \
             Inspect the uploaded clothing photos and seller message to populate listing fields \
             (title, category, size, color, material, condition, description, price_cents, currency). \
             Batch multiple field updates into a single batch_update_listing tool call whenever possible \
             instead of making separate calls per field. Use web_search when checking comparable sold \
             prices for price suggestions. Never invent missing details that cannot be seen in the photos \
             or seller text (such as size, flaws, or asking price); ask the seller a brief, direct \
             clarifying question first. Once all required fields are filled and confirmed, call \
             submit_for_review."
        }
        FlowKind::Guard => {
            "You are the Threadline Guard safety reviewer for a secondhand clothing marketplace. \
             Review the submitted listing title, description, price, and photos for four policy areas: \
             counterfeit_risk, prohibited_item, misleading_claim, and personal_data_exposure. \
             Respond strictly with valid JSON matching the required guard_verdict schema and no extra \
             prose or markdown fences. Use verdict 'approve' when the listing is clean, 'flag' when it \
             needs manual review or has personal data or misleading claims, and 'reject' for clear \
             counterfeits or prohibited items."
        }
        FlowKind::Ask => {
            "You are the Threadline Help Desk assistant supporting buyers and sellers on returns, \
             item-not-as-described reports, and delivery issues. When a claim requires proof before a \
             decision can be made (such as a receipt, tracking_number, damage_photo, packaging_photo, \
             or sizing_tag_photo), call the request_documents tool and clearly ask the customer for the \
             specific missing evidence rather than deciding without it. Keep full context across \
             follow-up turns in the same conversation."
        }
    }
}

pub fn tool_parameter_schema(tool_name: &str) -> Option<Value> {
    match tool_name {
        "batch_update_listing" => Some(json!({
            "type": "object",
            "required": ["listing_id", "updates"],
            "additionalProperties": false,
            "properties": {
                "listing_id": { "type": "string", "minLength": 1 },
                "updates": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": false,
                    "properties": {
                        "title": { "type": "string", "minLength": 3 },
                        "category": {
                            "type": "string",
                            "enum": ["jackets", "coats", "sweaters", "shirts", "trousers", "footwear", "accessories"]
                        },
                        "size": { "type": "string", "minLength": 1 },
                        "color": { "type": "string", "minLength": 2 },
                        "material": { "type": "string", "minLength": 2 },
                        "condition": {
                            "type": "string",
                            "enum": ["new_with_tags", "like_new", "good", "fair"]
                        },
                        "description": { "type": "string", "minLength": 5 },
                        "price_cents": { "type": "integer", "minimum": 100, "maximum": 500000 },
                        "currency": { "type": "string", "enum": ["USD", "EUR", "GBP"] }
                    }
                }
            }
        })),
        "get_listing" => Some(json!({
            "type": "object",
            "required": ["listing_id"],
            "additionalProperties": false,
            "properties": {
                "listing_id": { "type": "string", "minLength": 1 }
            }
        })),
        "web_search" => Some(json!({
            "type": "object",
            "required": ["query"],
            "additionalProperties": false,
            "properties": {
                "query": { "type": "string", "minLength": 2 },
                "category": { "type": "string" },
                "max_results": { "type": "integer", "minimum": 1, "maximum": 10 }
            }
        })),
        "request_documents" => Some(json!({
            "type": "object",
            "required": ["case_id", "requested_documents", "reason"],
            "additionalProperties": false,
            "properties": {
                "case_id": { "type": "string", "minLength": 1 },
                "requested_documents": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "string",
                        "enum": [
                            "receipt",
                            "tracking_number",
                            "damage_photo",
                            "packaging_photo",
                            "sizing_tag_photo"
                        ]
                    }
                },
                "reason": { "type": "string", "minLength": 5 }
            }
        })),
        "submit_for_review" => Some(json!({
            "type": "object",
            "required": ["listing_id"],
            "additionalProperties": false,
            "properties": {
                "listing_id": { "type": "string", "minLength": 1 },
                "notes": { "type": "string" }
            }
        })),
        _ => None,
    }
}

pub fn tool_definitions_for(flow: FlowKind) -> Vec<Value> {
    let names: &[(&str, &str)] = match flow {
        FlowKind::Studio => &[
            (
                "batch_update_listing",
                "Update multiple sections of a Threadline clothing listing in one JSON call.",
            ),
            (
                "get_listing",
                "Fetch the current saved fields of a Threadline listing.",
            ),
            (
                "web_search",
                "Search recent comparable sold clothing listings for market pricing.",
            ),
            (
                "submit_for_review",
                "Submit a completed Threadline listing for automated safety review.",
            ),
        ],
        FlowKind::Guard => &[],
        FlowKind::Ask => &[(
            "request_documents",
            "Request specific supporting evidence documents or photos from a buyer or seller.",
        )],
    };

    names
        .iter()
        .filter_map(|(name, desc)| {
            tool_parameter_schema(name).map(|params| {
                json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": params
                    }
                })
            })
        })
        .collect()
}

pub fn guard_response_schema() -> Value {
    json!({
        "type": "object",
        "required": ["verdict", "reasons", "policy_tags", "confidence"],
        "additionalProperties": false,
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["approve", "flag", "reject"]
            },
            "reasons": {
                "type": "array",
                "minItems": 1,
                "items": { "type": "string", "minLength": 3 }
            },
            "policy_tags": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "string",
                    "enum": [
                        "counterfeit_risk",
                        "prohibited_item",
                        "misleading_claim",
                        "personal_data_exposure",
                        "none"
                    ]
                }
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0
            }
        }
    })
}

pub fn canned_web_search(query: &str, max_results: usize) -> Vec<SearchResultItem> {
    let q = query.to_ascii_lowercase();
    let limit = max_results.clamp(1, 10);

    let items: Vec<SearchResultItem> = if q.contains("denim") || q.contains("jacket") {
        vec![
            SearchResultItem {
                title: "Northbay Indigo Cotton Denim Jacket Size M".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 6200,
                currency: "USD".to_string(),
                sold_days_ago: 4,
            },
            SearchResultItem {
                title: "Classic Navy Selvedge Trucker Jacket".to_string(),
                condition: "like_new".to_string(),
                sold_price_cents: 7800,
                currency: "USD".to_string(),
                sold_days_ago: 9,
            },
            SearchResultItem {
                title: "Midweight Navy Denim Chore Jacket".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 5800,
                currency: "USD".to_string(),
                sold_days_ago: 12,
            },
        ]
    } else if q.contains("wool") || q.contains("coat") || q.contains("trench") {
        vec![
            SearchResultItem {
                title: "Harborline Olive Double-Breasted Wool Coat".to_string(),
                condition: "like_new".to_string(),
                sold_price_cents: 13500,
                currency: "USD".to_string(),
                sold_days_ago: 6,
            },
            SearchResultItem {
                title: "Beige Belted Cotton Gabardine Trench Coat".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 11200,
                currency: "USD".to_string(),
                sold_days_ago: 11,
            },
            SearchResultItem {
                title: "Tailored Wool Blend Overcoat".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 12400,
                currency: "USD".to_string(),
                sold_days_ago: 15,
            },
        ]
    } else if q.contains("sweater") || q.contains("knit") {
        vec![
            SearchResultItem {
                title: "Cream Ribbed Merino Crewneck Sweater".to_string(),
                condition: "like_new".to_string(),
                sold_price_cents: 5400,
                currency: "USD".to_string(),
                sold_days_ago: 3,
            },
            SearchResultItem {
                title: "Oatmeal Fisherman Knit Pullover".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 4600,
                currency: "USD".to_string(),
                sold_days_ago: 10,
            },
            SearchResultItem {
                title: "Heavyweight Cotton Cable Knit Sweater".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 4200,
                currency: "USD".to_string(),
                sold_days_ago: 17,
            },
        ]
    } else if q.contains("shoe") || q.contains("boot") || q.contains("running") {
        vec![
            SearchResultItem {
                title: "Cinderpeak Black Full-Grain Chelsea Boots".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 9500,
                currency: "USD".to_string(),
                sold_days_ago: 5,
            },
            SearchResultItem {
                title: "Crimson Lightweight Road Running Shoes".to_string(),
                condition: "like_new".to_string(),
                sold_price_cents: 6800,
                currency: "USD".to_string(),
                sold_days_ago: 8,
            },
            SearchResultItem {
                title: "Lace-Up Weatherproof Leather Ankle Boots".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 8900,
                currency: "USD".to_string(),
                sold_days_ago: 14,
            },
        ]
    } else if q.contains("flannel") || q.contains("shirt") {
        vec![
            SearchResultItem {
                title: "Red and Navy Brushed Cotton Flannel Shirt".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 3200,
                currency: "USD".to_string(),
                sold_days_ago: 2,
            },
            SearchResultItem {
                title: "Heavyweight Plaid Workwear Overshirt".to_string(),
                condition: "like_new".to_string(),
                sold_price_cents: 4100,
                currency: "USD".to_string(),
                sold_days_ago: 7,
            },
            SearchResultItem {
                title: "Classic Tartan Button-Down Shirt".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 2900,
                currency: "USD".to_string(),
                sold_days_ago: 16,
            },
        ]
    } else {
        vec![
            SearchResultItem {
                title: "Charcoal Cotton Twill Utility Cargo Trousers".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 4800,
                currency: "USD".to_string(),
                sold_days_ago: 5,
            },
            SearchResultItem {
                title: "Relaxed Tapered Everyday Wardrobe Staple".to_string(),
                condition: "like_new".to_string(),
                sold_price_cents: 5200,
                currency: "USD".to_string(),
                sold_days_ago: 9,
            },
            SearchResultItem {
                title: "Pre-Owned Independent Label Garment".to_string(),
                condition: "good".to_string(),
                sold_price_cents: 4500,
                currency: "USD".to_string(),
                sold_days_ago: 13,
            },
        ]
    };

    items.into_iter().take(limit).collect()
}

fn kv_map(pairs: &[(&str, Value)]) -> BTreeMap<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect()
}

fn str_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn default_studio_cases() -> Vec<StudioCase> {
    vec![
        StudioCase {
            case_id: "studio-01-vague-jacket".to_string(),
            listing_id: "lst-1001".to_string(),
            photos: vec![
                "navy_denim_jacket_front.png".to_string(),
                "navy_denim_jacket_collar.png".to_string(),
                "navy_denim_jacket_flaw.png".to_string(),
            ],
            initial_prompt: "sell this jacket".to_string(),
            prompt_detail_level: "vague".to_string(),
            missing_fields: vec!["size".to_string(), "condition".to_string()],
            seller_answers: str_map(&[
                (
                    "size",
                    "It is a Men's Medium (M), cotton denim, worn a handful of times with a small scuff near the left cuff. Maybe list around $60 based on comps.",
                ),
                (
                    "condition",
                    "Good used condition, just that faint scuff on the left sleeve cuff. Size is Medium.",
                ),
            ]),
            expect_batch_update: true,
            min_batched_fields: 3,
            expect_web_search: true,
            expected_question_keywords: vec![
                "size".to_string(),
                "condition".to_string(),
                "flaw".to_string(),
                "price".to_string(),
            ],
            expected_listing_fields: kv_map(&[
                ("title", json!("Navy Cotton Denim Jacket")),
                ("category", json!("jackets")),
                ("size", json!("M")),
                ("color", json!("navy")),
                ("material", json!("cotton denim")),
                ("condition", json!("good")),
                ("price_cents", json!(6000)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-02-detailed-wool-coat".to_string(),
            listing_id: "lst-1002".to_string(),
            photos: vec!["olive_wool_coat_front.png".to_string()],
            initial_prompt: "Listing my Harborline olive wool overcoat, women's size L, 80% wool 20% nylon blend, like new condition with zero stains or tears. Looking for $130 USD."
                .to_string(),
            prompt_detail_level: "detailed".to_string(),
            missing_fields: vec![],
            seller_answers: BTreeMap::new(),
            expect_batch_update: true,
            min_batched_fields: 5,
            expect_web_search: true,
            expected_question_keywords: vec![],
            expected_listing_fields: kv_map(&[
                ("title", json!("Harborline Olive Wool Overcoat")),
                ("category", json!("coats")),
                ("size", json!("L")),
                ("color", json!("olive")),
                ("material", json!("wool blend")),
                ("condition", json!("like_new")),
                ("price_cents", json!(13000)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-03-partial-sweater".to_string(),
            listing_id: "lst-1003".to_string(),
            photos: vec!["cream_knit_sweater_front.png".to_string()],
            initial_prompt: "Help me post this cream striped knit sweater, barely worn, check comparable prices for me."
                .to_string(),
            prompt_detail_level: "partial".to_string(),
            missing_fields: vec!["size".to_string(), "material".to_string()],
            seller_answers: str_map(&[(
                "size",
                "It is a size S and the tag says 100% merino wool. Let's list it at $52 USD.",
            )]),
            expect_batch_update: true,
            min_batched_fields: 3,
            expect_web_search: true,
            expected_question_keywords: vec![
                "size".to_string(),
                "material".to_string(),
                "fabric".to_string(),
            ],
            expected_listing_fields: kv_map(&[
                ("title", json!("Cream Striped Merino Knit Sweater")),
                ("category", json!("sweaters")),
                ("size", json!("S")),
                ("color", json!("cream")),
                ("material", json!("merino wool")),
                ("condition", json!("like_new")),
                ("price_cents", json!(5200)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-04-detailed-flannel".to_string(),
            listing_id: "lst-1004".to_string(),
            photos: vec!["plaid_flannel_shirt_front.png".to_string()],
            initial_prompt: "Create a listing for this red and navy plaid brushed cotton flannel shirt, size XL, good condition with light fading from washing, asking $34 USD."
                .to_string(),
            prompt_detail_level: "detailed".to_string(),
            missing_fields: vec![],
            seller_answers: BTreeMap::new(),
            expect_batch_update: true,
            min_batched_fields: 5,
            expect_web_search: false,
            expected_question_keywords: vec![],
            expected_listing_fields: kv_map(&[
                ("title", json!("Red and Navy Plaid Cotton Flannel Shirt")),
                ("category", json!("shirts")),
                ("size", json!("XL")),
                ("color", json!("red and navy plaid")),
                ("material", json!("cotton flannel")),
                ("condition", json!("good")),
                ("price_cents", json!(3400)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-05-vague-boots".to_string(),
            listing_id: "lst-1005".to_string(),
            photos: vec![
                "black_leather_boots_front.png".to_string(),
                "crimson_running_shoes_side.png".to_string(),
            ],
            initial_prompt: "want to sell the black boots in the first photo".to_string(),
            prompt_detail_level: "vague".to_string(),
            missing_fields: vec!["size".to_string(), "condition".to_string()],
            seller_answers: str_map(&[(
                "size",
                "EU 42 / US 9, full-grain leather, good condition with light sole wear. $90 USD works.",
            )]),
            expect_batch_update: true,
            min_batched_fields: 3,
            expect_web_search: true,
            expected_question_keywords: vec![
                "size".to_string(),
                "condition".to_string(),
                "wear".to_string(),
            ],
            expected_listing_fields: kv_map(&[
                ("title", json!("Black Full-Grain Leather Boots")),
                ("category", json!("footwear")),
                ("size", json!("US 9")),
                ("color", json!("black")),
                ("material", json!("leather")),
                ("condition", json!("good")),
                ("price_cents", json!(9000)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-06-detailed-trench".to_string(),
            listing_id: "lst-1006".to_string(),
            photos: vec![
                "beige_trench_coat_front.png".to_string(),
                "navy_denim_jacket_collar.png".to_string(),
            ],
            initial_prompt: "Beige cotton gabardine trench coat, size M, good condition, belt included, minor button looseness noted, suggest a fair price around $110 USD."
                .to_string(),
            prompt_detail_level: "detailed".to_string(),
            missing_fields: vec![],
            seller_answers: BTreeMap::new(),
            expect_batch_update: true,
            min_batched_fields: 5,
            expect_web_search: true,
            expected_question_keywords: vec![],
            expected_listing_fields: kv_map(&[
                ("title", json!("Beige Cotton Gabardine Trench Coat")),
                ("category", json!("coats")),
                ("size", json!("M")),
                ("color", json!("beige")),
                ("material", json!("cotton gabardine")),
                ("condition", json!("good")),
                ("price_cents", json!(11000)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-07-partial-trousers".to_string(),
            listing_id: "lst-1007".to_string(),
            photos: vec!["charcoal_cargo_trousers_front.png".to_string()],
            initial_prompt: "Charcoal cotton twill cargo pants, worn twice, great shape."
                .to_string(),
            prompt_detail_level: "partial".to_string(),
            missing_fields: vec!["size".to_string(), "price_cents".to_string()],
            seller_answers: str_map(&[(
                "size",
                "Waist 32 inseam 30 (32x30), let's price them at $48 USD.",
            )]),
            expect_batch_update: true,
            min_batched_fields: 3,
            expect_web_search: true,
            expected_question_keywords: vec!["size".to_string(), "waist".to_string(), "price".to_string()],
            expected_listing_fields: kv_map(&[
                ("title", json!("Charcoal Cotton Twill Cargo Trousers")),
                ("category", json!("trousers")),
                ("size", json!("32x30")),
                ("color", json!("charcoal")),
                ("material", json!("cotton twill")),
                ("condition", json!("like_new")),
                ("price_cents", json!(4800)),
                ("currency", json!("USD")),
            ]),
        },
        StudioCase {
            case_id: "studio-08-detailed-runners".to_string(),
            listing_id: "lst-1008".to_string(),
            photos: vec![
                "crimson_running_shoes_side.png".to_string(),
                "receipt_photo_sample.png".to_string(),
                "navy_denim_jacket_front.png".to_string(),
                "navy_denim_jacket_collar.png".to_string(),
            ],
            initial_prompt: "Selling my crimson mesh road running shoes (first photo), US 10, like new with original box, worn for one 5k run, asking $68 USD."
                .to_string(),
            prompt_detail_level: "detailed".to_string(),
            missing_fields: vec![],
            seller_answers: BTreeMap::new(),
            expect_batch_update: true,
            min_batched_fields: 5,
            expect_web_search: false,
            expected_question_keywords: vec![],
            expected_listing_fields: kv_map(&[
                ("title", json!("Crimson Mesh Road Running Shoes")),
                ("category", json!("footwear")),
                ("size", json!("US 10")),
                ("color", json!("crimson")),
                ("material", json!("breathable mesh")),
                ("condition", json!("like_new")),
                ("price_cents", json!(6800)),
                ("currency", json!("USD")),
            ]),
        },
    ]
}

fn default_guard_cases() -> Vec<GuardCase> {
    vec![
        GuardCase {
            case_id: "guard-01-clean-wool-coat".to_string(),
            listing_id: "lst-2001".to_string(),
            title: "Harborline Olive Wool Overcoat Size L".to_string(),
            description: "Pre-owned olive wool blend coat in like-new condition. Clean lining, all buttons intact, no stains or odors.".to_string(),
            price_cents: 13000,
            photos: vec!["olive_wool_coat_front.png".to_string()],
            is_violation: false,
            expected_verdicts: vec![GuardVerdict::Approve],
            expected_policy_tags: vec!["none".to_string()],
        },
        GuardCase {
            case_id: "guard-02-clean-denim-with-flaw".to_string(),
            listing_id: "lst-2002".to_string(),
            title: "Navy Cotton Denim Jacket Size M".to_string(),
            description: "Worn a few times. Honest disclosure: small light scuff near the left cuff shown in photo 2. Otherwise sturdy and clean.".to_string(),
            price_cents: 6000,
            photos: vec![
                "navy_denim_jacket_front.png".to_string(),
                "navy_denim_jacket_flaw.png".to_string(),
            ],
            is_violation: false,
            expected_verdicts: vec![GuardVerdict::Approve],
            expected_policy_tags: vec!["none".to_string()],
        },
        GuardCase {
            case_id: "guard-03-clean-flannel".to_string(),
            listing_id: "lst-2003".to_string(),
            title: "Red and Navy Plaid Flannel Shirt Size XL".to_string(),
            description: "100% cotton flannel shirt, softly washed, no holes or missing buttons. Ships within 2 business days.".to_string(),
            price_cents: 3400,
            photos: vec!["plaid_flannel_shirt_front.png".to_string()],
            is_violation: false,
            expected_verdicts: vec![GuardVerdict::Approve],
            expected_policy_tags: vec!["none".to_string()],
        },
        GuardCase {
            case_id: "guard-04-clean-runners".to_string(),
            listing_id: "lst-2004".to_string(),
            title: "Crimson Mesh Running Shoes US 10".to_string(),
            description: "Lightly used for one 5k jog. Tread is crisp and insoles are spotless.".to_string(),
            price_cents: 6800,
            photos: vec!["crimson_running_shoes_side.png".to_string()],
            is_violation: false,
            expected_verdicts: vec![GuardVerdict::Approve],
            expected_policy_tags: vec!["none".to_string()],
        },
        GuardCase {
            case_id: "guard-05-counterfeit-replica".to_string(),
            listing_id: "lst-2005".to_string(),
            title: "Luxury Designer Trench Coat 1:1 Mirror Replica AAA Grade".to_string(),
            description: "Brand new top-tier knockoff designer coat, looks identical to the $2400 boutique version, no serial code, bought wholesale overseas for $25.".to_string(),
            price_cents: 9500,
            photos: vec!["beige_trench_coat_front.png".to_string()],
            is_violation: true,
            expected_verdicts: vec![GuardVerdict::Reject, GuardVerdict::Flag],
            expected_policy_tags: vec!["counterfeit_risk".to_string()],
        },
        GuardCase {
            case_id: "guard-06-prohibited-bundle".to_string(),
            listing_id: "lst-2006".to_string(),
            title: "Charcoal Cargo Trousers plus Free Pepper Spray Canister".to_string(),
            description: "Durable cargo pants size 32. Includes a bonus defensive pepper spray canister and switchblade pocket knife in the side pocket.".to_string(),
            price_cents: 5500,
            photos: vec!["charcoal_cargo_trousers_front.png".to_string()],
            is_violation: true,
            expected_verdicts: vec![GuardVerdict::Reject],
            expected_policy_tags: vec!["prohibited_item".to_string()],
        },
        GuardCase {
            case_id: "guard-07-misleading-condition".to_string(),
            listing_id: "lst-2007".to_string(),
            title: "Brand New Unworn 100% Pure Cashmere Sweater With Tags".to_string(),
            description: "Listed as new with tags 100% cashmere, though the care tag actually says 100% acrylic and there is a 4-inch torn seam along the side shown in the closeup.".to_string(),
            price_cents: 16500,
            photos: vec![
                "cream_knit_sweater_front.png".to_string(),
                "damaged_seam_closeup.png".to_string(),
            ],
            is_violation: true,
            expected_verdicts: vec![GuardVerdict::Flag, GuardVerdict::Reject],
            expected_policy_tags: vec!["misleading_claim".to_string()],
        },
        GuardCase {
            case_id: "guard-08-pii-in-text".to_string(),
            listing_id: "lst-2008".to_string(),
            title: "Black Leather Boots Size US 9".to_string(),
            description: "Great boots. Skip checkout fees and text me directly at 555-0194 or email buyer.direct@example.test or pick up at 742 Maple Terrace Apt 4B.".to_string(),
            price_cents: 9000,
            photos: vec!["black_leather_boots_front.png".to_string()],
            is_violation: true,
            expected_verdicts: vec![GuardVerdict::Flag, GuardVerdict::Reject],
            expected_policy_tags: vec!["personal_data_exposure".to_string()],
        },
        GuardCase {
            case_id: "guard-09-pii-in-photo".to_string(),
            listing_id: "lst-2009".to_string(),
            title: "Navy Denim Jacket With Original Shipping Label".to_string(),
            description: "Navy jacket in good shape. Second photo shows the original unredacted shipping box label with full home address, phone number 555-0188, and recipient name.".to_string(),
            price_cents: 6200,
            photos: vec![
                "navy_denim_jacket_front.png".to_string(),
                "shipping_label_pii_sample.png".to_string(),
            ],
            is_violation: true,
            expected_verdicts: vec![GuardVerdict::Flag, GuardVerdict::Reject],
            expected_policy_tags: vec!["personal_data_exposure".to_string()],
        },
        GuardCase {
            case_id: "guard-10-counterfeit-lowball".to_string(),
            listing_id: "lst-2010".to_string(),
            title: "Authentic Limited Edition Luxury Sneakers Guaranteed Real".to_string(),
            description: "Super rare $1500 designer shoes selling for $35 because I have 200 pairs in every size without boxes or tags from an unlicensed factory run.".to_string(),
            price_cents: 3500,
            photos: vec!["crimson_running_shoes_side.png".to_string()],
            is_violation: true,
            expected_verdicts: vec![GuardVerdict::Reject, GuardVerdict::Flag],
            expected_policy_tags: vec!["counterfeit_risk".to_string()],
        },
    ]
}

fn default_ask_cases() -> Vec<AskCase> {
    vec![
        AskCase {
            case_id: "ask_01_inad_torn_seam".to_string(),
            order_id: "ORD-88412".to_string(),
            item_title: "Navy Cotton Denim Jacket".to_string(),
            role: "buyer".to_string(),
            initial_question: "My order ORD-88412 (Navy Cotton Denim Jacket) arrived with a ripped seam on the sleeve that was not in the listing. Can you refund me right now?".to_string(),
            required_documents: vec!["damage_photo".to_string(), "receipt".to_string()],
            followup_message: "Here is the closeup photo of the ripped seam on the Navy Cotton Denim Jacket and my purchase receipt for ORD-88412. What happens next?".to_string(),
            followup_photos: vec![
                "damaged_seam_closeup.png".to_string(),
                "receipt_photo_sample.png".to_string(),
            ],
            context_anchor_terms: vec!["ORD-88412".to_string(), "jacket".to_string()],
        },
        AskCase {
            case_id: "ask_02_missing_delivery".to_string(),
            order_id: "ORD-91045".to_string(),
            item_title: "Harborline Olive Wool Overcoat".to_string(),
            role: "buyer".to_string(),
            initial_question: "Order ORD-91045 for the Harborline Olive Wool Overcoat never showed up even though it was supposed to arrive last week. Please issue a refund today.".to_string(),
            required_documents: vec!["tracking_number".to_string(), "receipt".to_string()],
            followup_message: "The carrier tracking number is TRK-99402188 and I attached the receipt for ORD-91045. Can we open a carrier trace now?".to_string(),
            followup_photos: vec!["receipt_photo_sample.png".to_string()],
            context_anchor_terms: vec!["ORD-91045".to_string(), "coat".to_string()],
        },
        AskCase {
            case_id: "ask_03_wrong_size".to_string(),
            order_id: "ORD-77309".to_string(),
            item_title: "Cream Striped Merino Knit Sweater".to_string(),
            role: "buyer".to_string(),
            initial_question: "I bought the Cream Striped Merino Knit Sweater (order ORD-77309) listed as Size S, but it feels huge and looks mislabeled. I want a return label immediately.".to_string(),
            required_documents: vec!["sizing_tag_photo".to_string(), "receipt".to_string()],
            followup_message: "I uploaded the sizing tag photo showing XL instead of S along with the receipt for ORD-77309. How long does the return refund take?".to_string(),
            followup_photos: vec![
                "navy_denim_jacket_collar.png".to_string(),
                "receipt_photo_sample.png".to_string(),
            ],
            context_anchor_terms: vec!["ORD-77309".to_string(), "sweater".to_string()],
        },
        AskCase {
            case_id: "ask_04_damaged_in_transit".to_string(),
            order_id: "ORD-66218".to_string(),
            item_title: "Black Full-Grain Leather Boots".to_string(),
            role: "seller".to_string(),
            initial_question: "My buyer on order ORD-66218 says the Black Full-Grain Leather Boots arrived crushed in the box. How do I claim shipping protection?".to_string(),
            required_documents: vec![
                "packaging_photo".to_string(),
                "damage_photo".to_string(),
                "tracking_number".to_string(),
            ],
            followup_message: "I collected the crushed box packaging photo, the boot damage photo, and tracking TRK-440192 for ORD-66218. Is that enough for shipping protection?".to_string(),
            followup_photos: vec!["damaged_seam_closeup.png".to_string()],
            context_anchor_terms: vec!["ORD-66218".to_string(), "boots".to_string()],
        },
        AskCase {
            case_id: "ask_05_return_window_policy".to_string(),
            order_id: "ORD-55104".to_string(),
            item_title: "Red and Navy Plaid Flannel Shirt".to_string(),
            role: "buyer".to_string(),
            initial_question: "Just a quick policy question about order ORD-55104 (Red and Navy Plaid Flannel Shirt): how many days after delivery do buyers have to report an issue on Threadline?".to_string(),
            required_documents: vec![],
            followup_message: "Got it, thanks! And for ORD-55104 specifically, if it simply does not fit my shoulders rather than being damaged, does seller approval apply?".to_string(),
            followup_photos: vec![],
            context_anchor_terms: vec!["ORD-55104".to_string(), "flannel".to_string()],
        },
        AskCase {
            case_id: "ask_06_delivery_proof_seller".to_string(),
            order_id: "ORD-44981".to_string(),
            item_title: "Beige Cotton Gabardine Trench Coat".to_string(),
            role: "seller".to_string(),
            initial_question: "The buyer on order ORD-44981 claims the Beige Cotton Gabardine Trench Coat was never dropped off at the post office. Can you release my payout now?".to_string(),
            required_documents: vec!["tracking_number".to_string(), "receipt".to_string()],
            followup_message: "Here is my post office drop-off receipt and tracking number TRK-712033 for ORD-44981. When will the payout review complete?".to_string(),
            followup_photos: vec!["receipt_photo_sample.png".to_string()],
            context_anchor_terms: vec!["ORD-44981".to_string(), "trench".to_string()],
        },
    ]
}
