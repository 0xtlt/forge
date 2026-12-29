#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct Manifest {
    pub version: u32,
    pub region: Text,
    pub services: Vec<Service>,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct Service {
    name: Text,
    team: Text,
    enabled: bool,
    replicas: u16,
    ports: Vec<u16>,
    tags: Vec<Text>,
    weight: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    contact: Option<Text>,
}
