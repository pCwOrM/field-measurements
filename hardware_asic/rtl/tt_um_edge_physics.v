// SPDX-License-Identifier: Apache-2.0
// Module: tt_um_edge_physics.v
// Target: Tiny Tapeout (SKY130 / IHP SG13G2 130 nm, 4x2 digital tile allocation)
// Description:
//   Standard Tiny Tapeout top-level harness exposing the zero-weight streaming
//   Edge Physics Coprocessor (Lag-1 + Patch P6) over 8-bit input & SPI readout.

`default_nettype none

module tt_um_edge_physics (
    input  wire [7:0] ui_in,   // Dedicated inputs: sensor byte stream
    output wire [7:0] uo_out,  // Dedicated outputs: telemetry status / nibble
    input  wire [7:0] uio_in,  // IOs: Input path (SPI + control)
    output wire [7:0] uio_out, // IOs: Output path (SPI MISO + IRQ)
    output wire [7:0] uio_oe,  // IOs: Enable path (1 = output)
    input  wire       ena,     // Always 1 when design is powered
    input  wire       clk,     // 25 MHz clock
    input  wire       rst_n    // Active-low reset
);

    wire sens_valid = uio_in[4] & ena;
    wire sens_sof   = uio_in[5] & ena;
    wire pkt_we     = uio_in[6];
    wire spi_sck    = uio_in[0];
    wire spi_cs_n   = uio_in[1];
    wire spi_mosi   = uio_in[2];

    reg [2:0]  byte_phase;
    reg [31:0] word_shift;
    reg        mmio_valid;
    reg        mmio_we;
    reg [7:0]  mmio_addr;
    reg [31:0] mmio_wdata;
    wire [31:0] mmio_rdata;
    wire        mmio_ready;
    wire        spi_miso;
    wire        irq_frame_done;
    wire        led_heartbeat;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            byte_phase <= 3'd0;
            word_shift <= 32'd0;
            mmio_valid <= 1'b0;
            mmio_we    <= 1'b1;
            mmio_addr  <= 8'h00;
            mmio_wdata <= 32'd0;
        end else if (ena) begin
            mmio_valid <= 1'b0;
            if (sens_sof) begin
                byte_phase <= 3'd0;
                mmio_valid <= 1'b1;
                mmio_we    <= 1'b1;
                mmio_addr  <= 8'h00;
                mmio_wdata <= 32'h0000_0005;
            end else if (sens_valid) begin
                if (byte_phase == 3'd0) begin
                    mmio_addr <= ui_in;
                    mmio_we   <= pkt_we;
                    if (!pkt_we) begin
                        mmio_valid <= 1'b1;
                        byte_phase <= 3'd0;
                    end else begin
                        byte_phase <= 3'd1;
                    end
                end else begin
                    word_shift <= {ui_in, word_shift[31:8]};
                    if (byte_phase == 3'd4) begin
                        byte_phase <= 3'd0;
                        mmio_valid <= 1'b1;
                        mmio_wdata <= {ui_in, word_shift[31:8]};
                    end else begin
                        byte_phase <= byte_phase + 3'd1;
                    end
                end
            end
        end
    end

    // Compact 16-pixel streaming line buffer sized for Tiny Tapeout tiles
    edge_physics_coprocessor #(
        .MAX_W  (16),
        .ADDR_W (4)
    ) u_epc_tt (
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

    // uio[3] = spi_miso (out), uio[7] = irq_frame_done (out); others input
    assign uio_oe  = 8'b1000_1000;
    assign uio_out = {irq_frame_done, 3'b000, spi_miso, 3'b000};
    assign uo_out  = {led_heartbeat, mmio_ready, mmio_rdata[5:0]};

endmodule

`default_nettype wire
