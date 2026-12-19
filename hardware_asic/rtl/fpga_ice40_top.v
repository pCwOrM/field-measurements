// SPDX-License-Identifier: Apache-2.0
// Module: fpga_ice40_top.v
// Target: Lattice iCE40UP5K-SG48I (LCSC C135942) on JLCPCB 4-Layer Carrier
// Description:
//   Complete top-level FPGA harness wiring `edge_physics_coprocessor` to
//   physical SG48 pins (`ice40up5k_constraints.pcf`) with 5-byte full-MMIO
//   packet framing on J2 + SPI slave telemetry readout + status LEDs.

`default_nettype none

module fpga_ice40_top (
    input  wire        clk,
    input  wire        rst_n,

    // SPI Slave Telemetry Interface (Header J2)
    input  wire        spi_sck,
    input  wire        spi_cs_n,
    input  wire        spi_mosi,
    output wire        spi_miso,

    // 12-pin Streaming Sensor & Full-MMIO Control Bus (Header J2)
    input  wire [11:0] input_in,

    // Status & Interrupt LEDs / Outputs
    output wire        irq_frame_done,
    output wire        led_heartbeat
);

    wire [7:0] sens_byte  = input_in[7:0];
    wire       sens_valid = input_in[8];
    wire       sens_sof   = input_in[9];
    wire       pkt_we     = input_in[10];
    wire       mode_sel   = input_in[11];

    reg [2:0]  byte_phase;
    reg [31:0] word_shift;
    reg        mmio_valid;
    reg        mmio_we;
    reg [7:0]  mmio_addr;
    reg [31:0] mmio_wdata;
    wire [31:0] mmio_rdata;
    wire        mmio_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            byte_phase <= 3'd0;
            word_shift <= 32'd0;
            mmio_valid <= 1'b0;
            mmio_we    <= 1'b1;
            mmio_addr  <= 8'h00;
            mmio_wdata <= 32'd0;
        end else begin
            mmio_valid <= 1'b0;
            if (sens_sof) begin
                byte_phase <= 3'd0;
                mmio_valid <= 1'b1;
                mmio_we    <= 1'b1;
                mmio_addr  <= 8'h00;
                mmio_wdata <= {28'd0, mode_sel, 1'b1, 1'b0, 1'b1};
            end else if (sens_valid) begin
                if (byte_phase == 3'd0) begin
                    mmio_addr <= sens_byte;
                    mmio_we   <= pkt_we;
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

    edge_physics_coprocessor #(
        .MAX_W  (64),
        .ADDR_W (6)
    ) u_epc_fpga (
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

endmodule

`default_nettype wire
