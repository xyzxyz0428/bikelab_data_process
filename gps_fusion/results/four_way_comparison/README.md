# Four-Way Comparison

The comparison branches are:

1. downstream GPS-position baseline with no observable yaw;
2. GPS position plus GNSS course;
3. GPS position plus GNSS course plus raw `gyro_z`;
4. GPS position plus GNSS course plus AHRS `headingspeed`.

All downstream branches use a common GNSS-position stream. Groups 2--4 use the
same course measurements, start gate, filter configuration, and coordinate
frames. Groups 3 and 4 differ only in yaw-rate source.

Use `full_run/four_way_evaluation_v3.json` for the archived numerical results.
Use `final_smoke/` only to validate the cleaned topology.

