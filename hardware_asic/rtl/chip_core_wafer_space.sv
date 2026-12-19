// SPDX-License-Identifier: Apache-2.0
// Module: chip_core_wafer_space.sv
// Target: wafer.space GF180MCU (wafer-space/gf180mcu-project-template 1:1 port parity)
// Description:
//   Drop-in `chip_core` implementation for `wafer-space/gf180mcu-project-template`
//   `src/chip_top.sv`. Supports BOTH Quarter Slot (`0p5x0p5`: 4 inputs, 38 bidirs,
//   4 analog) and Full Slot (`1x1`: 12 inputs, 40 bidirs, 2 analog) without changing
//   padring or PDN configuration. When compiled inside the wafer.space flow,
//   instantiates the two foundry `512x8` SRAM macros (`sram_0`, `sram_1`) as a
//   1 KiB telemetry/frame scratchpad matching `librelane/macros/macros_*.yaml`.

`default_nettype none

module chip_core #(
    parameter integer NUM_INPUT_PADS  = 12,
    parameter integer NUM_BIDIR_PADS  = 40,
    parameter integer NUM_ANALOG_PADS = 2
) (
    `ifdef USE_POWER_PINS
    inout  wire VDD,
    inout  wire VSS,
    `endif

    input  wire                      clk,       // 25 MHz nominal GF180MCU clock
    input  wire                      rst_n,     // active-low reset

    input  wire [NUM_INPUT_PADS-1:0] input_in,
    output wire [NUM_INPUT_PADS-1:0] input_pu,
    output wire [NUM_INPUT_PADS-1:0] input_pd,

    input  wire [NUM_BIDIR_PADS-1:0] bidir_in,
    output wire [NUM_BIDIR_PADS-1:0] bidir_out,
    output wire [NUM_BIDIR_PADS-1:0] bidir_oe,
    output wire [NUM_BIDIR_PADS-1:0] bidir_cs,
    output wire [NUM_BIDIR_PADS-1:0] bidir_sl,
    output wire [NUM_BIDIR_PADS-1:0] bidir_ie,
    output wire [NUM_BIDIR_PADS-1:0] bidir_pu,
    output wire [NUM_BIDIR_PADS-1:0] bidir_pd,

    inout  wire [NUM_ANALOG_PADS-1:0] analog
);

    // Pad configuration (disable internal pull-ups/downs on high-speed pins)
    assign input_pu = {NUM_INPUT_PADS{1'b0}};
    assign input_pd = {NUM_INPUT_PADS{1'b0}};
    assign bidir_cs = {NUM_BIDIR_PADS{1'b0}}; // CMOS input buffer
    assign bidir_sl = {NUM_BIDIR_PADS{1'b0}}; // fast slew
    assign bidir_pu = {NUM_BIDIR_PADS{1'b0}};
    assign bidir_pd = {NUM_BIDIR_PADS{1'b0}};

    // Slot-universal input mapping (works on 0p5x0p5 with 4 inputs AND 1x1 with 12 inputs):
    //   input_in[0]   -> sens_valid (packet byte strobe)
    //   input_in[1]   -> sens_sof   (frame_start / packet resync pulse)
    //   input_in[2]   -> pkt_we     (1 = write MMIO reg, 0 = read MMIO reg)
    //   input_in[3]   -> mode_sel   (0 = Fluid Lag-1, 1 = Bio Patch P6)
    //   bidir_in[2:0] -> SPI slave inputs (sck, cs_n, mosi)
    //   bidir_in[10:3]-> 8-bit packetized MMIO byte (Byte 0 = addr, Bytes 1..4 = wdata)
    wire       sens_valid = input_in[0];
    wire       sens_sof   = input_in[1];
    wire       pkt_we     = input_in[2];
    wire       mode_sel   = input_in[3];
    wire       spi_sck    = bidir_in[0];
    wire       spi_cs_n   = bidir_in[1];
    wire       spi_mosi   = bidir_in[2];
    wire [7:0] sens_byte  = bidir_in[10:3];

    wire spi_miso;
    wire irq_frame_done;
    wire led_heartbeat;

    // 5-byte full-MMIO packetizer (byte 0 = reg addr, bytes 1..4 = 32-bit word)
    reg [2:0]  byte_phase;
    reg [31:0] word_shift;
    reg        mmio_valid;
    reg        mmio_we;
    reg [7:0]  mmio_addr;
    reg [31:0] mmio_wdata;
    wire [31:0] mmio_rdata;
    wire        mmio_ready;
    reg  [8:0]  sram_addr;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            byte_phase <= 3'd0;
            word_shift <= 32'd0;
            mmio_valid <= 1'b0;
            mmio_we    <= 1'b1;
            mmio_addr  <= 8'h00;
            mmio_wdata <= 32'd0;
            sram_addr  <= 9'd0;
        end else begin
            mmio_valid <= 1'b0;
            if (sens_sof) begin
                byte_phase <= 3'd0;
                mmio_valid <= 1'b1;
                mmio_we    <= 1'b1;
                mmio_addr  <= 8'h00; // CTRL_STATUS: frame_start pulse
                mmio_wdata <= {28'd0, mode_sel, 1'b1, 1'b0, 1'b1};
                sram_addr  <= 9'd0;
            end else if (sens_valid) begin
                sram_addr <= sram_addr + 9'd1;
                if (byte_phase == 3'd0) begin
                    mmio_addr  <= sens_byte;
                    mmio_we    <= pkt_we;
                    if (!pkt_we) begin
                        mmio_valid <= 1'b1;
                        byte_phase <= 3'd0;
                    end else begin
                        byte_phase <= 3'd1;
                    end
                end else begin
                    word_shift <= {sens_byte, word_shift[31:8]};
                    if (byte_phase == 3'd4) begin
                        byte_phase <= 3'd0;
                        mmio_valid <= 1'b1;
                        mmio_wdata <= {sens_byte, word_shift[31:8]};
                    end else begin
                        byte_phase <= byte_phase + 3'd1;
                    end
                end
            end
        end
    end

    `ifdef SLOT_0P5X0P5
    // 8-column tileable streaming line buffer keeps standard-cell utilization
    // ~50% inside Quarter Slot (1.21 mm^2 free core after 2x 512x8 SRAM macros)
    // for congestion-free 5-metal GF180MCU PnR and 25 MHz timing closure.
    localparam integer EPC_MAX_W  = 8;
    localparam integer EPC_ADDR_W = 3;
    `else
    localparam integer EPC_MAX_W  = 64;
    localparam integer EPC_ADDR_W = 6;
    `endif

    edge_physics_coprocessor #(
        .MAX_W  (EPC_MAX_W),
        .ADDR_W (EPC_ADDR_W)
    ) u_epc (
        .clk            (clk),
        .rst_n          (rst_n),
        .bus_valid      (mmio_valid),
        .bus_we         (mmio_we),
        .bus_addr       (mmio_addr),
        .bus_wdata      (mmio_wdata),
        .bus_rdata      (mmio_rdata),
        .bus_ready      (mmio_ready),
        .spi_sck        (spi_sck),
        .spi_cs_n       (spi_cs_n),
        .spi_mosi       (spi_mosi),
        .spi_miso       (spi_miso),
        .irq_frame_done (irq_frame_done),
        .led_heartbeat  (led_heartbeat)
    );

    // Foundry 512x8 SRAM macros (instantiated in wafer.space GF180MCU LibreLane flow)
    wire [7:0] sram_0_out;
    wire [7:0] sram_1_out;
    `ifdef gf180mcu_xxx_ip_sram__sram512x8m8wm1
    `gf180mcu_xxx_ip_sram__sram512x8m8wm1 sram_0 (
        `ifdef USE_POWER_PINS
        .VDD  (VDD),
        .VSS  (VSS),
        `endif
        .CLK  (clk),
        .CEN  (~sens_valid),
        .GWEN (~pkt_we),
        .WEN  (8'h00),
        .A    (sram_addr),
        .D    (sens_byte),
        .Q    (sram_0_out)
    );

    `gf180mcu_xxx_ip_sram__sram512x8m8wm1 sram_1 (
        `ifdef USE_POWER_PINS
        .VDD  (VDD),
        .VSS  (VSS),
        `endif
        .CLK  (clk),
        .CEN  (~mmio_valid),
        .GWEN (~mmio_we),
        .WEN  (8'h00),
        .A    ({1'b0, mmio_addr}),
        .D    (mmio_wdata[7:0]),
        .Q    (sram_1_out)
    );
    `else
    assign sram_0_out = 8'h00;
    assign sram_1_out = 8'h00;
    `endif

    wire sram_parity = (^sram_0_out) ^ (^sram_1_out) ^ mmio_ready;

    // Bidirectional pad directions:
    //   [10:0]  inputs  (SPI [2:0] + 8-bit packet byte [10:3])
    //   [37:11] outputs (27 bits: spi_miso, irq, heartbeat, sram_parity, mmio_rdata[22:0])
    localparam integer OUT_PAD_START = 11;
    localparam integer EXTRA_PAD_W   = (NUM_BIDIR_PADS > 38) ? (NUM_BIDIR_PADS - 38) : 0;

    assign bidir_oe = {{(NUM_BIDIR_PADS - OUT_PAD_START){1'b1}}, {OUT_PAD_START{1'b0}}};
    assign bidir_ie = ~bidir_oe;

    wire [26:0] core_telemetry_out = {
        mmio_rdata[22:0],
        sram_parity,
        led_heartbeat,
        irq_frame_done,
        spi_miso
    };

    generate
        if (NUM_BIDIR_PADS > 38) begin : gen_pad_ext
            assign bidir_out = {{EXTRA_PAD_W{1'b0}}, core_telemetry_out, {OUT_PAD_START{1'b0}}};
        end else begin : gen_pad_exact
            assign bidir_out = {core_telemetry_out, {OUT_PAD_START{1'b0}}};
        end
    endgenerate

endmodule

`default_nettype wire
