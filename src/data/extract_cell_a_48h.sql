-- Keep every event in the extraction window for each sampled task key.
-- The hash uses task identity only, so sampling is independent of outcome.
SELECT
  time AS event_time_us,
  type AS event_code,
  CAST(collection_id AS STRING) AS collection_id,
  instance_index,
  collection_type,
  missing_type,
  priority,
  scheduling_class,
  resource_request.cpus AS requested_cpu,
  resource_request.memory AS requested_ram
FROM `google.com:google-cluster-data.clusterdata_2019_a.instance_events`
WHERE collection_type = 0
  AND time >= 0
  AND time < 172800000000
  AND collection_id IS NOT NULL
  AND instance_index IS NOT NULL
  AND MOD(FARM_FINGERPRINT(CONCAT(
    CAST(collection_id AS STRING), ':', CAST(instance_index AS STRING)
  )), 200) = 0;
