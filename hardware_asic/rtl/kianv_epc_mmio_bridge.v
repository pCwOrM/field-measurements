// SPDX-License-Identifier: Apache-2.0
// Module: kianv_epc_mmio_bridge.v
// Target: Full-Slot wafer.space GF180MCU SoC (`splinedrive/gf180mcu-kianv-rv32ima-sv32`)
// Description:
//   Exact drop-in peripheral bridge wiring KianV RV32IMA's native memory bus
//   (`cpu_mem_valid`, `cpu_mem_wstrb`, `cpu_mem_addr`, `cpu_mem_wdata`,
//   `cpu_mem_rdata`, `cpu_mem_ready`) directly to `edge_physics_coprocessor`
//   mapped at physical base address 0x3000_0000..0x3000_00FF (zero overlap
//   with KianV's 0x10_000_xxx peripherals, 0x11_100_000 reboot, 0x20_000_000
//   QSPI flash, or 0x80_000_000 SDRAM).

`default_nettype none

module kianv_epc_mmio_bridge #(
    parameter [31:0] BASE_ADDR = 32'h3000_0000,
    parameter integer MAX_W    = 64,
    parameter integer ADDR_W   = 6
) (
    input  wire        clk,
    input  wire        rst_n,

    // KianV RV32IMA native CPU bus (matches splinedrive/gf180mcu-kianv-rv32ima-sv32 src/soc.v)
    input  wire        cpu_mem_valid,
    input  wire [3:0]  cpu_mem_wstrb,
    input  wire [31:0] cpu_mem_addr,
    input  wire [31:0] cpu_mem_wdata,
    output wire [31:0] epc_mem_rdata,
    output wire        epc_mem_ready,
    output wire        epc_addr_match,

    // Optional external SPI telemetry & status signals
    input  wire        spi_sck,
    input  wire        spi_cs_n,
    input  wire        spi_mosi,
    output wire        spi_miso,
    output wire        irq_frame_done,
    output wire        led_heartbeat
);

    // Address decode: match 0x3000_00xx (256-byte MMIO aperture)
    assign epc_addr_match = (cpu_mem_addr[31:8] == BASE_ADDR[31:8]);
    wire epc_valid = cpu_mem_valid && epc_addr_match;
    wire epc_we    = |cpu_mem_wstrb;

    edge_physics_coprocessor #(
        .MAX_W  (MAX_W),
        .ADDR_W (ADDR_W)
    ) u_epc (
        .clk            (clk),
        .rst_n          (rst_n),
        .bus_valid      (epc_valid),
        .bus_we         (epc_we),
        .bus_addr       (cpu_mem_addr[7:0]),
        .bus_wdata      (cpu_mem_wdata),
        .bus_rdata      (epc_mem_rdata),
        .bus_ready      (epc_mem_ready),
        .spi_sck        (spi_sck),
        .spi_cs_n       (spi_cs_n),
        .spi_mosi       (spi_mosi),
        .spi_miso       (spi_miso),
        .irq_frame_done (irq_frame_done),
        .led_heartbeat  (led_heartbeat)
    );

endmodule

`default_nettype wire
