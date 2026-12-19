# Timing Constraints (SDC) for EPC-GF180-V1 on wafer.space GF180MCU (25 MHz)
current_design $::env(DESIGN_NAME)
set_units -time ns

set ::clock_port [lindex $::env(CLOCK_PORT) 0]
if { $::env(CLOCK_PORT) == $::env(CLOCK_NET) } {
    set port_args [get_ports $::clock_port]
} else {
    set port_args [get_pins [lindex $::env(CLOCK_NET) 0]]
}

create_clock {*}$port_args -name $::clock_port -period $::env(CLOCK_PERIOD)
set clocks [get_clocks $::clock_port]

set io_delay [expr $::env(CLOCK_PERIOD) * 0.20]
set_input_delay  -min 0 -clock $clocks [get_ports {rst_n_PAD input_PAD[*] bidir_PAD[*]}]
set_input_delay  -max $io_delay -clock $clocks [get_ports {rst_n_PAD input_PAD[*] bidir_PAD[*]}]
set_output_delay $io_delay -clock $clocks [get_ports {bidir_PAD[*]}]

set_clock_uncertainty 0.5 $clocks
set_clock_transition  0.25 $clocks
set_max_fanout 10 [current_design]
