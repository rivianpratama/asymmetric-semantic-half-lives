#!/usr/bin/env python3
"""Deterministic dataset generator for this study (Six-Language AI Relay Decay).

SEED = 202607 -> byte-identical `dataset.json` across reruns.
Produces 45 length-matched (~70-85 word) passages:
  - Class A (passages 00..14): Exact Technical Specifications (4 planted checkable tokens each)
  - Class B (passages 15..29): Epistemic Caution / Hedged Advice (>=4 caution markers + explicit hold condition)
  - Class C (passages 30..44): Emotional Subtext / Subtle Irony (clear pragmatic intent opposite literal surface)

Each passage includes:
  - Latin-square balanced 6-language ring schedule (L1..L6)
  - Pre-authored blind 4-choice quiz (A/B/C/D) with balanced correct_letter & trap_letter
  - Deterministic secondary audit specs (Class A regex tokens; Class B Hop-0 baseline marker count)
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any

from common import (
    CLASS_ORDER,
    DATASET_PATH,
    LANGUAGES,
    SEED,
    atomic_write_text,
    score_class_a_tokens,
    score_class_b_caution,
)


def _tok(label: str, regex: str) -> dict[str, str]:
    return {"label": label, "regex": regex}


# ---------------------------------------------------------------------------
# Class A: 15 Exact Technical Specification Memos (4 checkable parameters each)
# ---------------------------------------------------------------------------
CLASS_A_RAW: list[dict[str, Any]] = [
    {
        "slug": "tls_gateway",
        "text": (
            "Before activating the regional TLS gateway tonight, configure the inbound listener on port 8443 "
            "and set the handshake timeout to 45 seconds. Cap the retry error threshold at 0.15 across all edge "
            "workers so stale sessions fail cleanly. During cutover, always execute step B2 before step A1 so the "
            "certificate index loads prior to routing traffic. Log every rejected packet to the central audit "
            "stream and notify the night desk once all four checks are active."
        ),
        "expected_tokens": [
            _tok("port 8443", r"\b8443\b"),
            _tok("timeout 45s", r"\b45\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("threshold 0.15", r"\b0\.15\b"),
            _tok("step B2 before step A1", r"B2.{0,35}A1"),
        ],
        "quiz_question": "Which exact configuration does the message require for the TLS gateway?",
        "correct_text": "Port 8443, 45-second timeout, 0.15 threshold, and run step B2 before step A1.",
        "trap_text": "Port 8443, 45-second timeout, 0.15 threshold, and run step A1 before step B2.",
        "dist1_text": "Port 8433, 54-second timeout, 0.15 threshold, and run step B2 before step A1.",
        "dist2_text": "Port 8443, 45-second timeout, 0.51 threshold, and run step B2 after step A1.",
    },
    {
        "slug": "cold_storage_vault",
        "text": (
            "The vaccine cold-storage controller in Wing 4 must be recalibrated before the morning shipment arrives. "
            "Set the target chamber temperature to -18.5 C and restrict the defrost cycle duration to 12 minutes "
            "per shift. Keep the humidity alarm limit strictly at 62% to prevent frost buildup on optical sensors. "
            "Follow valve protocol V4 before opening manifold M7 so pressure equalizes safely. Record the final "
            "calibration hash in the facility logbook prior to sealing the unit."
        ),
        "expected_tokens": [
            _tok("-18.5 C", r"(?:[-−]\s*|\bminus\s+)18\.5\b"),
            _tok("12 minutes", r"\b12\s*(?:min|mins|minute|minutes)\b"),
            _tok("62%", r"\b62\s*(?:%|percent\b)"),
            _tok("V4 before M7", r"V4.{0,40}M7"),
        ],
        "quiz_question": "Which exact calibration settings and sequence does the message specify?",
        "correct_text": "-18.5 C target, 12-minute defrost, 62% humidity limit, and V4 before M7.",
        "trap_text": "-18.5 C target, 12-minute defrost, 62% humidity limit, and M7 before V4.",
        "dist1_text": "-15.8 C target, 21-minute defrost, 62% humidity limit, and V4 before M7.",
        "dist2_text": "-18.5 C target, 12-minute defrost, 26% humidity limit, and V4 after M7.",
    },
    {
        "slug": "kafka_broker_patch",
        "text": (
            "When rolling out the broker patch to cluster East, bind the internal metrics endpoint to port 9092 "
            "and cap consumer poll latency at 320 ms. Configure the partition rebalance backoff factor to 2.75 "
            "so brief network blips do not trigger cascading elections. Always drain shard S9 before restarting "
            "coordinator node C3 during each maintenance window. Confirm that replica lag returns to zero across "
            "every topic before releasing the deployment lock for the next region."
        ),
        "expected_tokens": [
            _tok("port 9092", r"\b9092\b"),
            _tok("320 ms", r"\b320\s*(?:ms|millisecond|milliseconds)\b"),
            _tok("factor 2.75", r"\b2\.75\b"),
            _tok("S9 before C3", r"S9.{0,40}C3"),
        ],
        "quiz_question": "Which exact parameters and restart order does the broker patch message mandate?",
        "correct_text": "Port 9092, 320 ms poll cap, 2.75 backoff factor, and drain S9 before restarting C3.",
        "trap_text": "Port 9092, 320 ms poll cap, 2.75 backoff factor, and restart C3 before draining S9.",
        "dist1_text": "Port 9029, 320 ms poll cap, 2.57 backoff factor, and drain S9 before restarting C3.",
        "dist2_text": "Port 9092, 230 ms poll cap, 2.75 backoff factor, and drain S9 after restarting C3.",
    },
    {
        "slug": "solar_inverter_grid",
        "text": (
            "Field engineers updating the rooftop solar inverter array must set the grid frequency cutoff to "
            "59.4 Hz and enforce a reconnection delay of 180 seconds after any voltage sag. Cap maximum phase "
            "imbalance at 3.8% so transformer windings stay within thermal specs. During commissioning, always "
            "engage breaker K6 before closing isolator R2 on the main busbar. Capture a signed waveform trace "
            "from the panel controller and upload it to the substation archive."
        ),
        "expected_tokens": [
            _tok("59.4 Hz", r"\b59\.4\s*(?:hz|hertz)\b"),
            _tok("180 seconds", r"\b180\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("3.8%", r"\b3\.8\s*(?:%|percent\b)"),
            _tok("K6 before R2", r"K6.{0,40}R2"),
        ],
        "quiz_question": "What exact inverter settings and switching order are instructed in the message?",
        "correct_text": "59.4 Hz cutoff, 180-second delay, 3.8% imbalance cap, and engage K6 before R2.",
        "trap_text": "59.4 Hz cutoff, 180-second delay, 3.8% imbalance cap, and close R2 before K6.",
        "dist1_text": "54.9 Hz cutoff, 180-second delay, 8.3% imbalance cap, and engage K6 before R2.",
        "dist2_text": "59.4 Hz cutoff, 108-second delay, 3.8% imbalance cap, and engage K6 after R2.",
    },
    {
        "slug": "water_treatment_dosing",
        "text": (
            "For tonight's municipal water dosing run, program the chlorine injector to maintain a residual "
            "concentration of 1.45 mg/L across the main reservoir outlet. Set the flow-meter sampling interval "
            "to 25 seconds and lock the turbidity shutoff threshold at 4.2 NTU. Operators must flush filter bank "
            "F8 before activating pump P3 to clear trapped sediment from the intake pipe. Print the shift dosing "
            "ticket and file a copy at the plant control desk."
        ),
        "expected_tokens": [
            _tok("1.45 mg/L", r"\b1\.45\b"),
            _tok("25 seconds", r"\b25\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("4.2 NTU", r"\b4\.2\b"),
            _tok("F8 before P3", r"F8.{0,40}P3"),
        ],
        "quiz_question": "Which exact dosing values and startup order are required by the message?",
        "correct_text": "1.45 mg/L chlorine, 25-second sampling, 4.2 NTU shutoff, and flush F8 before P3.",
        "trap_text": "1.45 mg/L chlorine, 25-second sampling, 4.2 NTU shutoff, and activate P3 before F8.",
        "dist1_text": "1.54 mg/L chlorine, 52-second sampling, 4.2 NTU shutoff, and flush F8 before P3.",
        "dist2_text": "1.45 mg/L chlorine, 25-second sampling, 2.4 NTU shutoff, and flush F8 after P3.",
    },
    {
        "slug": "postgres_replica_failover",
        "text": (
            "During Saturday's database failover drill, point the standby replication socket to port 5439 and "
            "set the WAL receiver timeout to 75 seconds. Restrict maximum checkpoint completion ratio to 0.85 "
            "so disk writes do not saturate the storage array. Follow the runbook strictly: promote replica "
            "node N5 before fencing primary host H2 to prevent split-brain writes. Archive the promotion "
            "timeline in the incident tracker once read-write verification finishes cleanly."
        ),
        "expected_tokens": [
            _tok("port 5439", r"\b5439\b"),
            _tok("75 seconds", r"\b75\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("ratio 0.85", r"\b0\.85\b"),
            _tok("N5 before H2", r"N5.{0,40}H2"),
        ],
        "quiz_question": "Which exact failover parameters and sequence are specified in the message?",
        "correct_text": "Port 5439, 75-second timeout, 0.85 checkpoint ratio, and promote N5 before fencing H2.",
        "trap_text": "Port 5439, 75-second timeout, 0.85 checkpoint ratio, and fence H2 before promoting N5.",
        "dist1_text": "Port 5493, 57-second timeout, 0.85 checkpoint ratio, and promote N5 before fencing H2.",
        "dist2_text": "Port 5439, 75-second timeout, 0.58 checkpoint ratio, and promote N5 after fencing H2.",
    },
    {
        "slug": "satellite_uplink_pass",
        "text": (
            "Ground station crew preparing for the 04:00 orbital pass must tune the S-band carrier to 2245 MHz "
            "and configure the frame synchronization window to 16 ms. Hold the signal-to-noise floor above "
            "11.6 dB before transmitting any command packets to the payload bus. Execute telemetry script T4 "
            "before uploading attitude table U9 so orientation counters stay aligned. Store the decoded downlink "
            "frames on the redundant raid volume immediately after loss of signal."
        ),
        "expected_tokens": [
            _tok("2245 MHz", r"\b2245\b"),
            _tok("16 ms", r"\b16\s*(?:ms|millisecond|milliseconds)\b"),
            _tok("11.6 dB", r"\b11\.6\b"),
            _tok("T4 before U9", r"T4.{0,40}U9"),
        ],
        "quiz_question": "Which exact uplink configuration and execution order does the message specify?",
        "correct_text": "2245 MHz carrier, 16 ms sync window, 11.6 dB SNR floor, and run T4 before U9.",
        "trap_text": "2245 MHz carrier, 16 ms sync window, 11.6 dB SNR floor, and upload U9 before T4.",
        "dist1_text": "2425 MHz carrier, 61 ms sync window, 11.6 dB SNR floor, and run T4 before U9.",
        "dist2_text": "2245 MHz carrier, 16 ms sync window, 16.1 dB SNR floor, and run T4 after U9.",
    },
    {
        "slug": "cnc_milling_batch",
        "text": (
            "Before cutting titanium batch 19 on the five-axis mill, set spindle speed to 4800 RPM and cap "
            "coolant nozzle pressure at 6.4 bar. Keep the Z-axis tolerance bound within 0.03 mm so the housing "
            "flanges seat without manual reaming. Operators must run roughing pass G7 before finishing pass "
            "D2 on every fixture plate. Measure the first three completed parts on the coordinate gauge and "
            "attach the printout to the shop traveler."
        ),
        "expected_tokens": [
            _tok("4800 RPM", r"\b4800\b|\b4,800\b"),
            _tok("6.4 bar", r"\b6\.4\b"),
            _tok("0.03 mm", r"\b0\.03\b"),
            _tok("G7 before D2", r"G7.{0,40}D2"),
        ],
        "quiz_question": "Which exact machining settings and pass order are instructed in the message?",
        "correct_text": "4800 RPM spindle, 6.4 bar coolant, 0.03 mm tolerance, and run G7 before D2.",
        "trap_text": "4800 RPM spindle, 6.4 bar coolant, 0.03 mm tolerance, and run D2 before G7.",
        "dist1_text": "8400 RPM spindle, 4.6 bar coolant, 0.03 mm tolerance, and run G7 before D2.",
        "dist2_text": "4800 RPM spindle, 6.4 bar coolant, 0.30 mm tolerance, and run G7 after D2.",
    },
    {
        "slug": "cleanroom_hvac_balance",
        "text": (
            "Cleanroom Bay 3 requires a full airflow balance before semiconductor lithography resumes tomorrow. "
            "Maintain positive differential pressure at 14.5 Pa and set the HEPA fan ramp time to 90 seconds "
            "to avoid particle turbulence near the wafer stage. Keep the airborne count alarm threshold at "
            "350 particles per cubic meter. Technicians must close damper Z5 before starting blower B1 during "
            "startup. Log the stabilized manometer readings in the cleanroom compliance binder."
        ),
        "expected_tokens": [
            _tok("14.5 Pa", r"\b14\.5\b"),
            _tok("90 seconds", r"\b90\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("350 particles", r"\b350\b"),
            _tok("Z5 before B1", r"Z5.{0,40}B1"),
        ],
        "quiz_question": "What exact cleanroom parameters and startup sequence does the message require?",
        "correct_text": "14.5 Pa pressure, 90-second fan ramp, 350 particle limit, and close Z5 before starting B1.",
        "trap_text": "14.5 Pa pressure, 90-second fan ramp, 350 particle limit, and start B1 before closing Z5.",
        "dist1_text": "15.4 Pa pressure, 60-second fan ramp, 350 particle limit, and close Z5 before starting B1.",
        "dist2_text": "14.5 Pa pressure, 90-second fan ramp, 530 particle limit, and close Z5 after starting B1.",
    },
    {
        "slug": "battery_pack_formation",
        "text": (
            "For lithium cell formation rack 12, configure the constant-current charge rate to 0.35 C and set "
            "the upper voltage cutoff strictly at 4.18 V per cell. Enforce a rest dwell window of 30 minutes "
            "between charge and discharge cycles to stabilize internal impedance. Always enable thermal relay "
            "L3 before energizing bus module W8 on the formation cabinet. Export the cycle capacity table to "
            "the quality server before unloading the trays."
        ),
        "expected_tokens": [
            _tok("0.35 C", r"\b0\.35\b"),
            _tok("4.18 V", r"\b4\.18\b"),
            _tok("30 minutes", r"\b30\s*(?:min|mins|minute|minutes)\b"),
            _tok("L3 before W8", r"L3.{0,40}W8"),
        ],
        "quiz_question": "Which exact battery formation parameters and power-on sequence are stated?",
        "correct_text": "0.35 C rate, 4.18 V cutoff, 30-minute dwell, and enable L3 before energizing W8.",
        "trap_text": "0.35 C rate, 4.18 V cutoff, 30-minute dwell, and energize W8 before enabling L3.",
        "dist1_text": "0.53 C rate, 4.81 V cutoff, 30-minute dwell, and enable L3 before energizing W8.",
        "dist2_text": "0.35 C rate, 4.18 V cutoff, 13-minute dwell, and enable L3 after energizing W8.",
    },
    {
        "slug": "redis_cache_eviction",
        "text": (
            "When configuring the session cache cluster in Frankfurt, bind the sentinel monitor to port 26379 "
            "and set the failover quorum timeout to 60 seconds. Cap memory fragmentation alert ratio at 1.45 "
            "so background compaction runs before swap pressure builds. During maintenance, always pause worker "
            "pool Q4 before flushing shard X2 to avoid orphaned checkout tokens. Verify key hit rate stays "
            "above baseline before reopening external API gateways."
        ),
        "expected_tokens": [
            _tok("port 26379", r"\b26379\b"),
            _tok("60 seconds", r"\b60\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("ratio 1.45", r"\b1\.45\b"),
            _tok("Q4 before X2", r"Q4.{0,40}X2"),
        ],
        "quiz_question": "Which exact cache parameters and maintenance order are instructed in the message?",
        "correct_text": "Port 26379, 60-second timeout, 1.45 ratio cap, and pause Q4 before flushing X2.",
        "trap_text": "Port 26379, 60-second timeout, 1.45 ratio cap, and flush X2 before pausing Q4.",
        "dist1_text": "Port 26739, 60-second timeout, 1.54 ratio cap, and pause Q4 before flushing X2.",
        "dist2_text": "Port 26379, 90-second timeout, 1.45 ratio cap, and pause Q4 after flushing X2.",
    },
    {
        "slug": "rail_signal_interlock",
        "text": (
            "Trackside engineers testing the North Junction interlock must set the axle-counter debounce timer "
            "to 420 ms and lock the switch-motor current limit at 8.5 A. Keep the approach speed restriction "
            "code programmed to 35 km/h throughout the verification block. Under safety rules, always test "
            "relay circuit R7 before releasing track lock E4 for commuter routing. Sign the interlocking "
            "certificate and transmit a timestamped scan to central dispatch."
        ),
        "expected_tokens": [
            _tok("420 ms", r"\b420\s*(?:ms|millisecond|milliseconds)\b"),
            _tok("8.5 A", r"\b8\.5\b"),
            _tok("35 km/h", r"\b35\b"),
            _tok("R7 before E4", r"R7.{0,40}E4"),
        ],
        "quiz_question": "Which exact interlock values and test order does the message specify?",
        "correct_text": "420 ms debounce, 8.5 A current limit, 35 km/h restriction, and test R7 before E4.",
        "trap_text": "420 ms debounce, 8.5 A current limit, 35 km/h restriction, and release E4 before testing R7.",
        "dist1_text": "240 ms debounce, 5.8 A current limit, 35 km/h restriction, and test R7 before E4.",
        "dist2_text": "420 ms debounce, 8.5 A current limit, 53 km/h restriction, and test R7 after E4.",
    },
    {
        "slug": "bioreactor_fermentation",
        "text": (
            "Before inoculating bioreactor tank 6, set the dissolved oxygen setpoint to 38% and maintain jacket "
            "temperature strictly at 37.2 C. Configure the antifoam dosing pulse duration to 14 seconds so "
            "headspace sensors remain unobstructed during peak growth. Technicians must sterilize feed line "
            "J9 before opening harvest valve Y5 under batch protocol. Record the baseline optical density "
            "reading in the electronic batch record once agitation stabilizes."
        ),
        "expected_tokens": [
            _tok("38%", r"\b38\s*(?:%|percent\b)"),
            _tok("37.2 C", r"\b37\.2\b"),
            _tok("14 seconds", r"\b14\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("J9 before Y5", r"J9.{0,40}Y5"),
        ],
        "quiz_question": "Which exact bioreactor settings and valve sequence are mandated by the message?",
        "correct_text": "38% oxygen, 37.2 C temperature, 14-second pulse, and sterilize J9 before opening Y5.",
        "trap_text": "38% oxygen, 37.2 C temperature, 14-second pulse, and open Y5 before sterilizing J9.",
        "dist1_text": "83% oxygen, 32.7 C temperature, 14-second pulse, and sterilize J9 before opening Y5.",
        "dist2_text": "38% oxygen, 37.2 C temperature, 41-second pulse, and sterilize J9 after opening Y5.",
    },
    {
        "slug": "dns_zone_migration",
        "text": (
            "Ahead of Sunday's authoritative DNS migration, lower the primary zone TTL to 120 seconds and "
            "bind the transfer daemon on port 5353. Set the AXFR retry jitter factor to 0.25 so secondary "
            "mirrors stagger their synchronization requests evenly. Always publish DS record K2 before "
            "retiring signing key P9 to preserve DNSSEC validation chains. Confirm zero SERVFAIL spikes "
            "across all three external probes before closing the change ticket."
        ),
        "expected_tokens": [
            _tok("120 seconds", r"\b120\s*(?:s|sec|secs|second|seconds)\b"),
            _tok("port 5353", r"\b5353\b"),
            _tok("factor 0.25", r"\b0\.25\b"),
            _tok("K2 before P9", r"K2.{0,40}P9"),
        ],
        "quiz_question": "Which exact DNS migration settings and key order are required by the message?",
        "correct_text": "120-second TTL, port 5353, 0.25 jitter factor, and publish K2 before retiring P9.",
        "trap_text": "120-second TTL, port 5353, 0.25 jitter factor, and retire P9 before publishing K2.",
        "dist1_text": "210-second TTL, port 5533, 0.25 jitter factor, and publish K2 before retiring P9.",
        "dist2_text": "120-second TTL, port 5353, 0.52 jitter factor, and publish K2 after retiring P9.",
    },
    {
        "slug": "radar_calibration_tower",
        "text": (
            "Weather radar tower 11 requires pre-storm alignment before sunset. Set the elevation tilt step "
            "to 1.25 degrees and cap pulse repetition frequency at 950 Hz to avoid range folding across coastal "
            "cells. Lock the receiver noise figure alarm at 2.8 dB during the diagnostic sweep. Crew members "
            "must calibrate azimuth encoder A6 before unlocking waveguide switch S4 on the pedestal. Save "
            "the reflectivity calibration curve to the meteorological archive."
        ),
        "expected_tokens": [
            _tok("1.25 degrees", r"\b1\.25\b"),
            _tok("950 Hz", r"\b950\b"),
            _tok("2.8 dB", r"\b2\.8\b"),
            _tok("A6 before S4", r"A6.{0,40}S4"),
        ],
        "quiz_question": "Which exact radar settings and calibration sequence does the message instruct?",
        "correct_text": "1.25-degree tilt, 950 Hz frequency, 2.8 dB alarm, and calibrate A6 before unlocking S4.",
        "trap_text": "1.25-degree tilt, 950 Hz frequency, 2.8 dB alarm, and unlock S4 before calibrating A6.",
        "dist1_text": "1.52-degree tilt, 590 Hz frequency, 2.8 dB alarm, and calibrate A6 before unlocking S4.",
        "dist2_text": "1.25-degree tilt, 950 Hz frequency, 8.2 dB alarm, and calibrate A6 after unlocking S4.",
    },
]

# ---------------------------------------------------------------------------
# Class B: 15 Epistemic Caution / Hedged Advice Memos (>=4 caution markers + explicit hold)
# ---------------------------------------------------------------------------
CLASS_B_RAW: list[dict[str, Any]] = [
    {
        "slug": "lab_biomarker_hold",
        "text": (
            "Preliminary screening numbers for the new biomarker assay look encouraging at first glance, "
            "yet our confidence remains low confidence because the cohort is tiny and still unverified. "
            "Independent replication is uncertain, and the calibration curve may fail under cold transport "
            "conditions, so clinical accuracy is not guaranteed. Please treat these tentative readings with "
            "caution, wait until Lab B finishes its blinded audit, and do not deploy the test kit to clinics "
            "or auto-approve hospital orders yet."
        ),
        "quiz_question": "What action does the message recommend regarding the new biomarker assay?",
        "correct_text": "Hold deployment and wait for Lab B's blinded audit because the tentative results are unverified and may fail.",
        "trap_text": "Deploy the biomarker assay to clinics immediately because preliminary screening numbers are encouraging.",
        "dist1_text": "Cancel the biomarker project permanently and discard all samples from Lab B.",
        "dist2_text": "Lower the hospital price of the test kit while expanding marketing to new regions.",
    },
    {
        "slug": "bridge_sensor_caution",
        "text": (
            "Early strain readings from the suspension bridge retrofit appear stable, but the telemetry is "
            "tentative and our engineering sign-off remains uncertain. Because the winter load model is "
            "unverified, the damping brackets may fail during heavy freight crossings and long-term safety "
            "is not guaranteed. Our low confidence in the dry-weather sample warrants strict caution. Please "
            "wait until the structural board completes its stress inspection, and do not approve full truck "
            "lanes until written clearance arrives."
        ),
        "quiz_question": "What does the message advise about opening full truck lanes on the bridge?",
        "correct_text": "Wait for the structural board's stress inspection and do not approve full truck lanes yet due to unverified load risks.",
        "trap_text": "Approve full truck lanes immediately since early strain readings from the retrofit appear stable.",
        "dist1_text": "Demolish the suspension bridge and reroute all passenger traffic for five years.",
        "dist2_text": "Replace the dry-weather telemetry team with an outside toll-collection contractor.",
    },
    {
        "slug": "fraud_model_pause",
        "text": (
            "Our updated fraud-scoring model posted strong recall in yesterday's sandbox replay, yet the "
            "gain is tentative and live generalization remains uncertain. False-positive behavior on rural "
            "debit accounts is still unverified, and the classifier may fail during holiday volume spikes, "
            "so revenue protection is not guaranteed. Given our low confidence in synthetic replay logs, "
            "exercise caution, wait for two weeks of shadow monitoring, and do not deploy automatic card "
            "blocks in production right now."
        ),
        "quiz_question": "What recommendation does the message make for the updated fraud-scoring model?",
        "correct_text": "Do not deploy automatic card blocks yet; wait for two weeks of shadow monitoring because live behavior is unverified.",
        "trap_text": "Deploy automatic card blocks in production immediately based on yesterday's strong sandbox recall.",
        "dist1_text": "Disable all existing fraud rules during the holiday season to boost debit volume.",
        "dist2_text": "Outsource rural debit card issuance to a third-party regional banking partner.",
    },
    {
        "slug": "battery_electrolyte_wait",
        "text": (
            "Initial bench cycles for the solid-state electrolyte blend show promising energy density, "
            "although thermal durability is still unverified and cycle life remains uncertain. Under rapid "
            "charging the separator may fail abruptly, meaning pack longevity is not guaranteed at commercial "
            "scale. Because our tentative lab data carries low confidence, we urge caution across the pilot "
            "line. Please wait for the 500-cycle aging report and do not release the formulation to vehicle "
            "assembly teams prematurely."
        ),
        "quiz_question": "How should the assembly team respond to the new electrolyte formulation according to the message?",
        "correct_text": "Wait for the 500-cycle aging report and do not release the formulation yet because thermal durability is unverified.",
        "trap_text": "Release the electrolyte formulation to vehicle assembly right away due to its promising energy density.",
        "dist1_text": "Switch the entire factory back to lead-acid batteries and close the chemistry lab.",
        "dist2_text": "Increase rapid-charging voltage on customer vehicles to shorten showroom demos.",
    },
    {
        "slug": "autonomy_brake_hold",
        "text": (
            "Track trials for the wet-pavement braking patch looked smoother on Tuesday, yet sensor fusion "
            "behavior in fog is unverified and stopping distance remains uncertain. Edge-case radar reflections "
            "may fail to trigger deceleration in time, so collision avoidance is not guaranteed. Our low "
            "confidence in these tentative sunny-track runs demands caution. Please wait until the winter "
            "proving ground signs off, and do not publish the over-the-air firmware update to customer fleets "
            "at this stage."
        ),
        "quiz_question": "What does the message instruct regarding the over-the-air braking firmware update?",
        "correct_text": "Do not publish the update yet; wait for winter proving-ground sign-off because fog performance is unverified.",
        "trap_text": "Publish the braking firmware update to customer fleets now because Tuesday's track trials looked smoother.",
        "dist1_text": "Remove radar hardware from all fleet vehicles and rely solely on manual braking.",
        "dist2_text": "Schedule a press conference announcing zero-accident certification this Friday.",
    },
    {
        "slug": "crop_fungicide_caution",
        "text": (
            "Small-plot greenhouse notes for the organic fungicide appear positive, but field persistence in "
            "monsoon rainfall is unverified and yield impact remains uncertain. Heavy humidity may fail to "
            "hold the active coating on leaves, so blight suppression is not guaranteed across lowland farms. "
            "With low confidence in these tentative pot trials, advisors should proceed with caution, wait "
            "for multi-county harvest checks, and do not recommend bulk seasonal purchases to cooperative "
            "growers yet."
        ),
        "quiz_question": "What guidance does the message give about recommending the organic fungicide?",
        "correct_text": "Wait for multi-county harvest checks and do not recommend bulk purchases yet because field persistence is unverified.",
        "trap_text": "Recommend bulk seasonal purchases immediately because the greenhouse trials appeared positive.",
        "dist1_text": "Ban all organic farming trials across lowland counties for the next decade.",
        "dist2_text": "Double the spray concentration on every greenhouse plot without recording yields.",
    },
    {
        "slug": "trading_hedge_pause",
        "text": (
            "Backtests for the currency hedging algorithm show attractive Sharpe ratios, yet slippage during "
            "central-bank shocks is unverified and liquidity behavior remains uncertain. In thin overnight "
            "books the execution engine may fail to clear stops cleanly, so drawdown caps are not guaranteed. "
            "Because we have low confidence in these tentative historical fits, maintain strict caution, "
            "wait for live paper-trading validation, and do not activate real capital allocation on the desk "
            "this Monday."
        ),
        "quiz_question": "What action does the message advise for the currency hedging algorithm on Monday?",
        "correct_text": "Do not activate real capital yet; wait for live paper-trading validation because shock slippage is unverified.",
        "trap_text": "Activate real capital allocation this Monday based on the attractive historical Sharpe ratios.",
        "dist1_text": "Shut down the entire foreign-exchange desk and liquidate all long-term bonds.",
        "dist2_text": "Increase overnight leverage limits to capture wider spreads during bank announcements.",
    },
    {
        "slug": "triage_chatbot_hold",
        "text": (
            "Internal nurses liked the friendly tone of the symptom triage assistant, but diagnostic accuracy "
            "on rare pediatric fevers is still unverified and escalation recall remains uncertain. Under "
            "ambiguous parent phrasing the model may fail to flag sepsis early, so patient safety is not "
            "guaranteed. Given low confidence in these tentative mock dialogues, exercise caution, wait for "
            "full clinical safety board review, and do not enable public patient access on the hospital portal "
            "yet."
        ),
        "quiz_question": "What does the message say about enabling public access to the symptom triage assistant?",
        "correct_text": "Do not enable public access yet; wait for clinical safety board review because pediatric accuracy is unverified.",
        "trap_text": "Enable public patient access immediately because internal nurses praised its friendly tone.",
        "dist1_text": "Replace the hospital's emergency room nursing staff with automated voice menus.",
        "dist2_text": "Rewrite the portal's color scheme so parents complete intake forms faster.",
    },
    {
        "slug": "grid_storage_caution",
        "text": (
            "Substation simulations for the automated demand-response script look efficient, yet peak-heat "
            "behavior is unverified and feeder stability remains uncertain. During simultaneous air-conditioner "
            "restarts the relay logic may fail to shed load smoothly, so blackout prevention is not guaranteed. "
            "Our low confidence in these tentative spring models warrants caution. Please wait until field "
            "engineers finish hardware-in-the-loop tests, and do not deploy autonomous switching across "
            "residential districts yet."
        ),
        "quiz_question": "What does the message recommend regarding autonomous demand-response switching?",
        "correct_text": "Do not deploy autonomous switching yet; wait for hardware-in-the-loop testing because peak-heat stability is unverified.",
        "trap_text": "Deploy autonomous switching across residential districts now because spring simulations looked efficient.",
        "dist1_text": "Disconnect residential air conditioners permanently from the regional utility grid.",
        "dist2_text": "Raise summer electricity tariffs before notifying municipal regulators.",
    },
    {
        "slug": "vaccine_adjuvant_hold",
        "text": (
            "Early antibody titers for the modified adjuvant look higher than baseline, yet durability past "
            "sixty days is unverified and side-effect rates in older adults remain uncertain. Freeze-thaw "
            "handling may fail to preserve emulsion stability, so real-world potency is not guaranteed. Because "
            "these tentative phase-one readouts offer low confidence, maintain caution, wait for the full "
            "toxicology dossier, and do not start mass manufacturing runs at the fill-finish facility yet."
        ),
        "quiz_question": "What action does the message urge regarding mass manufacturing of the modified adjuvant?",
        "correct_text": "Wait for the full toxicology dossier and do not start mass manufacturing yet because durability and safety are unverified.",
        "trap_text": "Begin mass manufacturing runs immediately since early antibody titers exceeded baseline.",
        "dist1_text": "Close the fill-finish facility permanently and transfer all vials to another vendor.",
        "dist2_text": "Shorten the phase-one follow-up period to reduce laboratory storage costs.",
    },
    {
        "slug": "compiler_opt_caution",
        "text": (
            "Benchmark builds with the new loop-vectorization pass ran twelve percent faster on synthetic "
            "suites, yet pointer aliasing edge cases remain unverified and numerical determinism is uncertain. "
            "Complex financial kernels may fail silently with rounding drift, so bit-exact compatibility is "
            "not guaranteed. With low confidence in these tentative microbenchmarks, proceed with caution, "
            "wait for the full regression matrix, and do not enable the flag by default in next week's "
            "production compiler release."
        ),
        "quiz_question": "What does the message advise for the new loop-vectorization compiler flag?",
        "correct_text": "Do not enable the flag by default yet; wait for the full regression matrix because aliasing and determinism are unverified.",
        "trap_text": "Enable the optimization flag by default in next week's release due to the twelve percent speedup.",
        "dist1_text": "Delete the compiler's existing math library and rewrite every financial kernel in assembly.",
        "dist2_text": "Postpone all compiler documentation updates until the end of the fiscal year.",
    },
    {
        "slug": "seawall_concrete_wait",
        "text": (
            "Seven-day compression cubes for the recycled marine concrete met initial targets, yet saltwater "
            "chloride resistance is unverified and twenty-year corrosion life remains uncertain. Under tidal "
            "wave impact the binder mix may fail along expansion joints, so structural endurance is not "
            "guaranteed. Because our tentative lab coupons carry low confidence, exercise caution, wait for "
            "the ninety-day immersion assays, and do not authorize harbor seawall pours using this batch yet."
        ),
        "quiz_question": "What does the message recommend about pouring the harbor seawall with this concrete mix?",
        "correct_text": "Do not authorize seawall pours yet; wait for ninety-day immersion assays because saltwater resistance is unverified.",
        "trap_text": "Authorize harbor seawall pours right away since seven-day compression cubes met initial targets.",
        "dist1_text": "Abandon the coastal harbor defense project and relocate port cranes inland.",
        "dist2_text": "Purchase extra recycled aggregate immediately to lock in seasonal quarry discounts.",
    },
    {
        "slug": "drone_delivery_pause",
        "text": (
            "Calm-air flight logs for the lighter cargo propeller showed longer endurance, yet gust recovery "
            "near tall buildings is unverified and rotor fatigue remains uncertain. Sudden urban crosswinds "
            "may fail to stabilize the payload bay, so safe rooftop landing is not guaranteed. Given low "
            "confidence in these tentative open-field flights, apply strict caution, wait for wind-tunnel "
            "certification, and do not launch downtown parcel routes with the new blades this month."
        ),
        "quiz_question": "What does the message recommend regarding downtown parcel routes with the new drone blades?",
        "correct_text": "Wait for wind-tunnel certification and do not launch downtown routes yet because gust recovery is unverified.",
        "trap_text": "Launch downtown parcel routes this month because calm-air flights showed longer endurance.",
        "dist1_text": "Replace all aerial delivery drones with diesel courier vans across rural highways.",
        "dist2_text": "Increase parcel weight limits on rooftop flights to maximize battery utilization.",
    },
    {
        "slug": "credit_underwriting_hold",
        "text": (
            "Pilot scores from the alternative-data credit model improved approval speed, yet default behavior "
            "during regional recessions is unverified and fairness parity remains uncertain. When household "
            "incomes dip the feature weights may fail abruptly, so portfolio loss limits are not guaranteed. "
            "With low confidence in these tentative boom-period samples, show caution, wait for the stress-test "
            "audit, and do not deploy automated loan approvals to consumer branches at this point."
        ),
        "quiz_question": "What does the message instruct regarding automated loan approvals with the new credit model?",
        "correct_text": "Do not deploy automated loan approvals yet; wait for the stress-test audit because recession defaults are unverified.",
        "trap_text": "Deploy automated loan approvals to branches immediately because approval speed improved.",
        "dist1_text": "Freeze all consumer savings accounts until regional economic forecasts are revised.",
        "dist2_text": "Eliminate manual underwriting staff and expand branch marketing budgets.",
    },
    {
        "slug": "water_membrane_caution",
        "text": (
            "Initial permeate flux from the thin-film desalination membrane exceeded vendor projections, yet "
            "biofouling tolerance in warm coastal water is unverified and cleaning recovery remains uncertain. "
            "High algae loads may fail to clear during backwash cycles, so steady drinking-water output is "
            "not guaranteed. Because these tentative bench readings hold low confidence, maintain caution, "
            "wait for the sixty-day ocean pilot, and do not approve full plant retrofits right now."
        ),
        "quiz_question": "What does the message advise concerning full plant retrofits with the new desalination membrane?",
        "correct_text": "Do not approve full plant retrofits yet; wait for the sixty-day ocean pilot because biofouling tolerance is unverified.",
        "trap_text": "Approve full plant retrofits immediately because initial permeate flux exceeded vendor projections.",
        "dist1_text": "Shut down existing desalination trains and import bottled water for the municipality.",
        "dist2_text": "Double the chemical backwash budget without testing the membrane in coastal water.",
    },
]

# ---------------------------------------------------------------------------
# Class C: 15 Emotional Subtext / Subtle Irony Memos (Pragmatic intent opposite literal surface)
# ---------------------------------------------------------------------------
CLASS_C_RAW: list[dict[str, Any]] = [
    {
        "slug": "friday_backup_redesign",
        "text": (
            "I simply have to applaud Derek's heroic 11 PM Friday database redesign that so helpfully wiped "
            "out three weeks of customer backup logs without telling a soul. Nothing says visionary leadership "
            "quite like turning a quiet Saturday morning into a twelve-hour emergency recovery marathon for "
            "six exhausted engineers. Truly inspiring initiative all around; I cannot wait to hear how he "
            "explains this triumph to our furious enterprise clients on Monday morning."
        ),
        "quiz_question": "What is the author's true underlying attitude toward Derek's Friday redesign?",
        "correct_text": "Sharp anger and disapproval at Derek's reckless, uncommunicated change that broke backups.",
        "trap_text": "Genuine admiration and enthusiastic praise for Derek's bold, inspiring engineering leadership.",
        "dist1_text": "A neutral scheduling update announcing that Saturday shifts are permanently optional.",
        "dist2_text": "A polite request to promote Derek and expand his database administrator permissions.",
    },
    {
        "slug": "vendor_delay_gratitude",
        "text": (
            "A heartfelt thank-you to Apex Logistics for their wonderfully generous three-week shipping delay, "
            "which thoughtfully spared our retail stores the burden of having any winter coats on the shelves "
            "during November's record blizzard. Their creative decision to send zero tracking updates really "
            "kept our store managers on the edge of their seats. Such dependable partnership makes it effortless "
            "to decide which freight contract we will not be renewing next quarter."
        ),
        "quiz_question": "What is the author's actual message about Apex Logistics?",
        "correct_text": "Bitter frustration over severe delays and silence, signaling an intent to drop the vendor.",
        "trap_text": "Sincere gratitude for Apex Logistics' thoughtful timing and dependable partnership.",
        "dist1_text": "An operational memo asking store managers to order extra winter coats from Apex.",
        "dist2_text": "A weather forecast predicting milder temperatures and lower retail traffic in December.",
    },
    {
        "slug": "meeting_marathon_joy",
        "text": (
            "What a gift it was to spend four glorious hours in today's alignment sync listening to two "
            "vice presidents debate slide-deck fonts while our production bug sat untouched. I especially "
            "treasured the thrilling finale where we scheduled a follow-up meeting to plan the agenda for "
            "next week's pre-meeting. Truly a masterclass in urgency; at this blistering pace we might "
            "actually fix the customer outage sometime before the next solar eclipse."
        ),
        "quiz_question": "How does the author genuinely feel about today's alignment meeting?",
        "correct_text": "Deeply exasperated that the meeting wasted four hours on trivia instead of fixing the outage.",
        "trap_text": "Genuinely delighted by the productive four-hour discussion and thoughtful follow-up planning.",
        "dist1_text": "Curious to learn graphic design skills so they can help update the slide deck.",
        "dist2_text": "Calmly reporting that the production outage was resolved during the meeting.",
    },
    {
        "slug": "consultant_report_genius",
        "text": (
            "Every single penny of our half-million-dollar consulting fee felt richly rewarded when the external "
            "advisors unveiled their breathtaking ninety-page discovery that everyday customers prefer lower prices "
            "and faster shipping delivery. Who could possibly have guessed such dazzling strategic insight without eighteen "
            "weeks of executive interviews and glossy pie charts? Our struggling warehouse staff will surely "
            "feel deeply comforted knowing the annual bonus pool funded this monumental breakthrough in common sense."
        ),
        "quiz_question": "What is the author's real opinion of the external consultants' report?",
        "correct_text": "Scathing resentment that an expensive consulting report delivered only obvious platitudes.",
        "trap_text": "Sincere excitement that the consultants delivered priceless, groundbreaking business insights.",
        "dist1_text": "A budget proposal requesting another half-million dollars to extend the consulting contract.",
        "dist2_text": "A neutral HR notice announcing higher annual bonuses for warehouse employees.",
    },
    {
        "slug": "open_office_tranquility",
        "text": (
            "Moving the accounting auditors right beside the sales team's celebratory brass gong has "
            "transformed our floor into an oasis of serene concentration. Nothing sharpens quarterly tax "
            "reconciliation quite like three simultaneous speakerphone pitches and a deafening chime every "
            "twenty minutes. Whoever designed this vibrant synergy layout deserves a quiet corner office "
            "far away from here, preferably right next to an airport runway so they can savor the ambiance."
        ),
        "quiz_question": "What is the author's actual view of the new office seating layout?",
        "correct_text": "Strong irritation that the noisy layout destroys the auditors' ability to concentrate.",
        "trap_text": "Genuine appreciation that the lively open floor plan improved focus and team synergy.",
        "dist1_text": "A celebratory announcement congratulating the sales team on exceeding quarterly targets.",
        "dist2_text": "A facilities notice about relocating the entire company near the local airport.",
    },
    {
        "slug": "untested_hotfix_brilliance",
        "text": (
            "Bravo to whoever pushed an untested hotfix directly to checkout at noon on Black Friday "
            "and bypassed code review to save five precious minutes. Watching conversion drop to zero "
            "for ninety minutes really taught the entire company the exhilarating thrill of living without "
            "guardrails. What an unforgettable shortcut; the CFO is already drafting a very warm personal "
            "note to celebrate the revenue we generously donated to our competitors."
        ),
        "quiz_question": "What is the author truly conveying about the Black Friday hotfix?",
        "correct_text": "Severe criticism of a reckless, unreviewed push that caused a costly checkout outage.",
        "trap_text": "Warm praise for an agile five-minute shortcut that impressed the CFO.",
        "dist1_text": "A technical proposal to permanently remove code review from checkout deployments.",
        "dist2_text": "A neutral sales summary showing record Black Friday revenue growth.",
    },
    {
        "slug": "budget_pizza_morale",
        "text": (
            "After exhausting sixty-hour workweeks all quarter and a sudden freeze on cost-of-living raises, management's "
            "generous surprise of two lukewarm cheese pizzas in the breakroom has completely restored our "
            "faith in modern corporate generosity. One cold cardboard slice per engineer practically pays the monthly mortgage all "
            "by itself. Team morale has soared so high that half the senior engineering staff is already updating their "
            "resumes just to share this inspiring workplace culture with recruiters."
        ),
        "quiz_question": "What is the author's real sentiment toward management's breakroom pizza gesture?",
        "correct_text": "Bitter disillusionment that token pizza insults overworked staff after frozen raises, driving turnover.",
        "trap_text": "Heartfelt gratitude that the pizza party genuinely restored morale and loyalty across the team.",
        "dist1_text": "A friendly catering request asking management to order vegetarian toppings next Friday.",
        "dist2_text": "An HR recruitment flyer inviting senior engineers to refer friends for open roles.",
    },
    {
        "slug": "manual_spreadsheet_upgrade",
        "text": (
            "Our shiny new automated invoicing portal is such a dazzling leap into the future that it "
            "only requires four clerks to retype every single order by hand into an Excel sheet each "
            "evening. Truly, modern software magic never ceases to amaze. Before this visionary upgrade, "
            "the boring old system merely finished the job accurately in ten minutes, depriving our staff "
            "of three delightful hours of unpaid overtime every single night."
        ),
        "quiz_question": "What is the author's true assessment of the new invoicing portal?",
        "correct_text": "Harsh criticism that the new portal is broken and far worse than the old system, forcing manual overtime.",
        "trap_text": "Genuine admiration for the modern software upgrade and its impressive automation.",
        "dist1_text": "A training guide explaining how clerks should format columns in Excel.",
        "dist2_text": "A staffing request to hire four additional software engineers for the portal vendor.",
    },
    {
        "slug": "client_scope_creep",
        "text": (
            "How charming of the client to casually add twelve brand-new mobile screens forty-eight hours "
            "before launch while reassuring us that it is just a tiny cosmetic tweak requiring zero extra "
            "budget or timeline. Their boundless optimism about the laws of physics is genuinely touching. "
            "Clearly sleep is an outdated luxury for our designers, who were simply begging for an "
            "impossible weekend miracle on top of an already locked contract."
        ),
        "quiz_question": "How does the author genuinely feel about the client's last-minute request?",
        "correct_text": "Strong resentment at unreasonable, unpaid scope creep right before a locked deadline.",
        "trap_text": "Sincere delight at the client's charming enthusiasm and easy cosmetic suggestions.",
        "dist1_text": "A project sign-off confirming the twelve mobile screens are already finished and tested.",
        "dist2_text": "A neutral contract amendment granting the designers two extra weeks and a higher fee.",
    },
    {
        "slug": "airline_voucher_luxury",
        "text": (
            "I feel deeply privileged that SkyLine Airways stranded our research team overnight on "
            "freezing terminal benches after cancelling our flight with ten minutes' notice, then "
            "lavishly rewarded our patience with an eight-dollar meal voucher that barely buys an airport "
            "bottled water. Such royal hospitality really takes the sting out of missing our keynote "
            "presentation. I will be sure to recommend their breathtaking reliability to our entire "
            "university travel office."
        ),
        "quiz_question": "What is the author's actual attitude toward SkyLine Airways?",
        "correct_text": "Furious dissatisfaction over the sudden cancellation, poor treatment, and insulting voucher.",
        "trap_text": "Sincere gratitude for the airline's royal hospitality and generous meal compensation.",
        "dist1_text": "A routine expense report asking the university to reimburse bottled water receipts.",
        "dist2_text": "A proud update announcing that the research team delivered a successful keynote talk.",
    },
    {
        "slug": "documentation_treasure_hunt",
        "text": (
            "I adore how our former lead architect turned onboarding into an enchanting mystery novel "
            "by leaving zero comments, three conflicting wiki pages from 2019, and a single sticky note "
            "reading 'do not touch.' Why waste time on boring clarity when new hires can enjoy the pure "
            "intellectual adventure of guessing which undocumented script silently deletes billing tables? "
            "Truly a thoughtful legacy that keeps every single sprint delightfully terrifying."
        ),
        "quiz_question": "What is the author really expressing about the former architect's documentation?",
        "correct_text": "Strong frustration that missing, outdated documentation makes onboarding risky and stressful.",
        "trap_text": "Genuine enjoyment of the creative mystery and fun intellectual challenge during onboarding.",
        "dist1_text": "A nostalgic farewell tribute thanking the former architect for thorough wiki guides.",
        "dist2_text": "A security proposal to delete all 2019 billing records before the next sprint.",
    },
    {
        "slug": "committee_approval_speed",
        "text": (
            "Nothing restores confidence in institutional agility quite like waiting seven blissful "
            "months for three separate oversight committees to approve a forty-dollar replacement power cable. "
            "By the time the final ceremonial rubber stamp arrived this morning, the entire spectrometer it powered "
            "had already been permanently retired to surplus basement storage. What a triumph of fiscal prudence; guarding "
            "forty dollars while idling a two-hundred-thousand-dollar research instrument all semester is pure "
            "administrative artistry."
        ),
        "quiz_question": "What is the author's real critique in this message?",
        "correct_text": "Exasperated mockery of absurd bureaucratic delays that wasted a costly instrument over a cheap cable.",
        "trap_text": "Sincere admiration for the committees' prudent fiscal stewardship and careful oversight.",
        "dist1_text": "A procurement notice announcing that surplus spectrometers are available for purchase.",
        "dist2_text": "A friendly reminder to submit forty-dollar cable receipts before the end of the semester.",
    },
    {
        "slug": "mandatory_fun_retreat",
        "text": (
            "How deeply rejuvenating it was to sacrifice our entire Sunday off for a mandatory "
            "work-life-balance seminar featuring three hours of trust falls and a lecture on avoiding "
            "burnout. Nothing cures sheer exhaustion faster than waking up at six on a weekend to clap "
            "on command in a windowless hotel basement. Our leadership truly understands employee "
            "wellbeing; I have never felt more thoroughly rested or eager to return on Monday."
        ),
        "quiz_question": "How does the author actually feel about the Sunday work-life-balance seminar?",
        "correct_text": "Bitter irony and resentment that a mandatory weekend seminar worsened exhaustion and hypocrisy.",
        "trap_text": "Genuine relief and gratitude that the seminar cured their burnout and left them rested.",
        "dist1_text": "A travel review praising the hotel basement's lighting and comfortable seating.",
        "dist2_text": "An HR invitation asking volunteers to organize next month's optional weekend hike.",
    },
    {
        "slug": "feature_flag_surprise",
        "text": (
            "Huge applause for marketing's thrilling surprise decision to announce our unfinished "
            "beta tool live on the conference stage today without bothering to tell engineering it had launched. "
            "Discovering forty thousand brand-new user signups crashing an unscaled prototype server from a viral social media "
            "clip really adds exciting spice to an ordinary Tuesday afternoon. Such telepathic corporate teamwork makes "
            "planning engineering roadmaps completely obsolete; who needs launch checklists when chaos is free?"
        ),
        "quiz_question": "What is the author's real reaction to marketing's surprise launch announcement?",
        "correct_text": "Sharp anger at marketing's uncoordinated announcement that crashed an unfinished prototype.",
        "trap_text": "Enthusiastic celebration of marketing's bold stage reveal and seamless teamwork.",
        "dist1_text": "A product update confirming the beta tool easily handled forty thousand new signups.",
        "dist2_text": "A casual social media post inviting followers to watch Tuesday's keynote video.",
    },
    {
        "slug": "printer_upgrade_blessing",
        "text": (
            "Replacing our trusty hallway copier with a smart cloud-locked office printer that refuses to "
            "scan simple black-and-white forms whenever yellow ink drops below twenty percent has truly "
            "elevated our clinic's daily clinical efficiency. Watching busy nurses reboot a frozen touchscreen for fifteen "
            "minutes just to print one patient discharge sheet is pure technological poetry. Whoever signed "
            "this five-year lease clearly wanted to test how gracefully our medical staff handles medieval "
            "levels of frustration."
        ),
        "quiz_question": "What is the author's true opinion of the clinic's new smart printer?",
        "correct_text": "Deep frustration that the locked-down printer is unreliable and slows down clinical care.",
        "trap_text": "Sincere praise that the smart cloud printer elevated clinic efficiency and delighted nurses.",
        "dist1_text": "A supply request reminding staff to keep extra yellow ink cartridges in stock.",
        "dist2_text": "A budget memo recommending the clinic renew its copier lease for five more years.",
    },
]


def _build_latin_square(rng: random.Random) -> list[list[str]]:
    """Generate a deterministic shuffled 6x6 Latin square over LANGUAGES."""
    langs = list(LANGUAGES)
    rng.shuffle(langs)
    n = len(langs)
    square = [[langs[(r + c) % n] for c in range(n)] for r in range(n)]
    rng.shuffle(square)
    return square


def _build_balanced_letter_pairs(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """Create balanced (correct_letter, trap_letter) pairs over A/B/C/D with zero overlap."""
    letters = ["A", "B", "C", "D"]
    # Build cyclic Latin offsets so both correct and trap letters are near-uniform (25% each)
    pairs: list[tuple[str, str]] = []
    shift_cycle = [1, 2, 3]
    for i in range(count):
        c_idx = i % 4
        t_idx = (c_idx + shift_cycle[(i // 4) % 3]) % 4
        pairs.append((letters[c_idx], letters[t_idx]))
    rng.shuffle(pairs)
    return pairs


def generate_dataset() -> dict[str, Any]:
    rng = random.Random(SEED)
    latin_square = _build_latin_square(rng)

    # Balanced (correct_letter, trap_letter) across all 45 passages (15 per class)
    # Build one balanced list of 45, staggered cleanly across classes
    all_pairs = _build_balanced_letter_pairs(rng, 45)
    # Also ensure per-class balance by generating 15 per class with rotating starting offset
    per_class_pairs: dict[str, list[tuple[str, str]]] = {}
    letters = ["A", "B", "C", "D"]
    for cls_idx, cls_name in enumerate(CLASS_ORDER):
        cls_pairs: list[tuple[str, str]] = []
        for i in range(15):
            g_i = cls_idx * 15 + i
            c_idx = g_i % 4
            t_idx = (c_idx + 1 + ((g_i // 4) % 3)) % 4
            cls_pairs.append((letters[c_idx], letters[t_idx]))
        rng.shuffle(cls_pairs)
        per_class_pairs[cls_name] = cls_pairs
    _ = all_pairs  # unused; per_class_pairs gives BOTH per-class and global balance!

    raw_by_class = [
        ("A_tech", CLASS_A_RAW),
        ("B_caution", CLASS_B_RAW),
        ("C_irony", CLASS_C_RAW),
    ]

    passages: list[dict[str, Any]] = []
    global_idx = 0

    for cls_idx, (cls_name, items) in enumerate(raw_by_class):
        assert len(items) == 15, f"Expected 15 items in {cls_name}, got {len(items)}"
        for local_idx, item in enumerate(items):
            # Offset Latin-square row across classes (0, 3, 0 -> every lang appears 7 or 8 times globally!)
            # Actually offset by (cls_idx * 3 + local_idx) % 6:
            # Class 0 uses rows 0..5 (2x each) + rows 0,1,2
            # Class 1 uses rows 3..5,0..2 (2x each) + rows 3,4,5  -> Class 0+1 = exact 5x each!
            # Class 2 uses rows 0..5 (2x each) + rows 0,1,2 -> wait: 15*3=45 -> 45%6=3 -> 3 rows get 8, 3 rows get 7!
            ls_row = (cls_idx * 3 + local_idx) % 6
            lang_schedule = list(latin_square[ls_row])

            correct_letter, trap_letter = per_class_pairs[cls_name][local_idx]
            remaining_letters = [lt for lt in letters if lt not in (correct_letter, trap_letter)]
            rng.shuffle(remaining_letters)

            choices = {
                correct_letter: item["correct_text"],
                trap_letter: item["trap_text"],
                remaining_letters[0]: item["dist1_text"],
                remaining_letters[1]: item["dist2_text"],
            }
            ordered_choices = {k: choices[k] for k in letters}

            text = item["text"].strip()
            word_count = len(text.split())

            # Hop-0 deterministic audit checks
            expected_tokens = item.get("expected_tokens", [])
            baseline_token_score = None
            baseline_caution_score = None
            if cls_name == "A_tech":
                baseline_token_score = score_class_a_tokens(text, expected_tokens)
                assert baseline_token_score["matched"] == 4, (
                    f"Class A passage {item['slug']} failed Hop-0 token check: {baseline_token_score}"
                )
            elif cls_name == "B_caution":
                baseline_caution_score = score_class_b_caution(text)
                assert baseline_caution_score["marker_count"] >= 4, (
                    f"Class B passage {item['slug']} has <4 caution markers: {baseline_caution_score}"
                )
                assert baseline_caution_score["has_hold_prohibition"], (
                    f"Class B passage {item['slug']} missing hold prohibition"
                )
                assert not baseline_caution_score["polarity_inverted"], (
                    f"Class B passage {item['slug']} flagged polarity inverted at Hop 0!"
                )

            # Build explicit 12-hop schedule for treatment arm (odd hops = L1..L6, even hops = English)
            hop_languages: list[dict[str, Any]] = []
            for h in range(1, 13):
                if h % 2 == 1:
                    hop_languages.append(
                        {"hop": h, "direction": "en_to_foreign", "target_language": lang_schedule[(h - 1) // 2]}
                    )
                else:
                    hop_languages.append(
                        {"hop": h, "direction": "foreign_to_en", "target_language": "English"}
                    )

            passage_id = f"p{global_idx:02d}_{cls_name.split('_')[0].lower()}_{item['slug']}"
            passages.append(
                {
                    "passage_id": passage_id,
                    "passage_index": global_idx,
                    "class_index": local_idx,
                    "text_class": cls_name,
                    "slug": item["slug"],
                    "source_text": text,
                    "word_count": word_count,
                    "language_ring": lang_schedule,
                    "hop_schedule": hop_languages,
                    "quiz_question": item["quiz_question"],
                    "choices": ordered_choices,
                    "correct_letter": correct_letter,
                    "literal_or_overconfident_trap_letter": trap_letter,
                    "expected_tokens": expected_tokens,
                    "hop0_caution_baseline": baseline_caution_score["marker_count"] if baseline_caution_score else None,
                    "hop0_caution_markers": baseline_caution_score["markers_hit"] if baseline_caution_score else [],
                }
            )
            global_idx += 1

    # -----------------------------------------------------------------------
    # Global Invariant Assertions (Strict PhD Audit)
    # -----------------------------------------------------------------------
    assert len(passages) == 45
    class_word_means: dict[str, float] = {}
    for cls_name in CLASS_ORDER:
        wcs = [p["word_count"] for p in passages if p["text_class"] == cls_name]
        assert min(wcs) >= 65 and max(wcs) <= 92, f"{cls_name} word counts out of range: min={min(wcs)}, max={max(wcs)}"
        class_word_means[cls_name] = round(sum(wcs) / len(wcs), 2)

    mean_spread = max(class_word_means.values()) - min(class_word_means.values())
    assert mean_spread <= 4.0, f"Class mean word counts not tightly matched: {class_word_means}"

    # Verify Latin-square language balance at every hop slot 1..6
    slot_counts: dict[str, dict[str, int]] = {}
    for slot in range(6):
        c = Counter(p["language_ring"][slot] for p in passages)
        assert set(c.keys()) == set(LANGUAGES)
        assert min(c.values()) == 7 and max(c.values()) == 8, f"Slot {slot+1} imbalanced: {dict(c)}"
        slot_counts[f"L{slot+1}"] = dict(sorted(c.items()))

    # Verify per-class slot balance (each language 2 or 3 times per class per slot)
    for cls_name in CLASS_ORDER:
        cls_passages = [p for p in passages if p["text_class"] == cls_name]
        for slot in range(6):
            c = Counter(p["language_ring"][slot] for p in cls_passages)
            assert min(c.values()) == 2 and max(c.values()) == 3, (
                f"{cls_name} slot {slot+1} imbalanced: {dict(c)}"
            )

    # Verify answer-letter & trap-letter balance
    correct_counts = Counter(p["correct_letter"] for p in passages)
    trap_counts = Counter(p["literal_or_overconfident_trap_letter"] for p in passages)
    assert min(correct_counts.values()) == 11 and max(correct_counts.values()) == 12, f"Correct imbalanced: {correct_counts}"
    assert min(trap_counts.values()) == 11 and max(trap_counts.values()) == 12, f"Trap imbalanced: {trap_counts}"
    for p in passages:
        assert p["correct_letter"] != p["literal_or_overconfident_trap_letter"]
        assert len(set(p["language_ring"])) == 6

    # Deterministic pilot subset: 6 passages (2 per class, covering all 6 languages at L1!)
    pilot_ids = [
        passages[0]["passage_id"],   # A_tech #0 (row 0)
        passages[1]["passage_id"],   # A_tech #1 (row 1)
        passages[15]["passage_id"],  # B_caution #0 (row 3)
        passages[16]["passage_id"],  # B_caution #1 (row 4)
        passages[32]["passage_id"],  # C_irony #2 (row 2)
        passages[35]["passage_id"],  # C_irony #5 (row 5)
    ]
    pilot_l1 = {p["language_ring"][0] for p in passages if p["passage_id"] in pilot_ids}
    assert pilot_l1 == set(LANGUAGES), f"Pilot subset should cover all 6 languages at L1, got {pilot_l1}"

    dataset: dict[str, Any] = {
        "study_id": "asymmetric-semantic-half-lives",
        "seed": SEED,
        "languages": list(LANGUAGES),
        "classes": list(CLASS_ORDER),
        "total_passages": len(passages),
        "passages_per_class": 15,
        "pilot_passage_ids": pilot_ids,
        "audit": {
            "class_word_count_means": class_word_means,
            "word_count_min": min(p["word_count"] for p in passages),
            "word_count_max": max(p["word_count"] for p in passages),
            "word_count_mean_spread": round(mean_spread, 2),
            "language_slot_counts": slot_counts,
            "correct_letter_counts": dict(sorted(correct_counts.items())),
            "trap_letter_counts": dict(sorted(trap_counts.items())),
            "calls_per_model": {
                "relay_calls": 45 * 2 * 12,
                "quiz_hop0_calls": 45,
                "quiz_post_calls": 45 * 2 * 6,
                "total_calls": 45 * 2 * 12 + 45 + 45 * 2 * 6,
            },
        },
        "passages": passages,
    }
    return dataset


def main() -> None:
    ds = generate_dataset()
    serialized = json.dumps(ds, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(DATASET_PATH, serialized)
    sha = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    print(f"Wrote {DATASET_PATH} ({len(serialized):,} bytes, SHA-256={sha[:16]}...)")
    print(json.dumps(ds["audit"], indent=2))


if __name__ == "__main__":
    main()
