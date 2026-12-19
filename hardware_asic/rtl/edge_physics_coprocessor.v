// SPDX-License-Identifier: Apache-2.0
// Module: edge_physics_coprocessor.v
// Project: EPC-GF180-V1 (Edge Physics Coprocessor & KianV SoC Peripheral)
// Description:
//   Unified 32-bit MMIO coprocessor combining lag1_conservation_core and
//   patch_p6_rms_core with a KianV RV32IMA-compatible valid/ready bus plus
//   a lightweight SPI slave telemetry shift port for standalone deployment.

`default_nettype none

module edge_physics_coprocessor #(
    parameter integer MAX_W  = 64,
    parameter integer ADDR_W = 6
) (
    input  wire        clk,
    input  wire        rst_n,

    // 32-bit MMIO peripheral bus (KianV RV32IMA / Wishbone-compatible)
    input  wire        bus_valid,
    input  wire        bus_we,
    input  wire [7:0]  bus_addr,
    input  wire [31:0] bus_wdata,
    output reg  [31:0] bus_rdata,
    output reg         bus_ready,

    // Lightweight SPI slave telemetry readout (Mode 0)
    input  wire        spi_sck,
    input  wire        spi_cs_n,
    input  wire        spi_mosi,
    output wire        spi_miso,

    // Status & interrupts
    output wire        irq_frame_done,
    output wire        led_heartbeat
);

    localparam [7:0] SILICON_ID = 8'hE7;

    // Control registers
    reg               reg_enable;
    reg               reg_mode_p6;
    reg               reg_frame_start;
    reg [ADDR_W-1:0]  reg_grid_w_m1;
    reg [15:0]        reg_grid_h;
    reg [23:0]        hb_counter;

    // Streaming trigger registers
    reg               fluid_pix_valid;
    reg signed [15:0] fluid_u_in;
    reg signed [15:0] fluid_v_in;
    reg signed [15:0] fluid_s_in;
    reg signed [15:0] fluid_om_prev;
    reg signed [15:0] fluid_dsx_prev;
    reg signed [15:0] fluid_dsy_prev;

    reg               p6_pix_valid;
    reg [2:0]         p6_ch_idx;
    reg [15:0]        p6_pix_in;
    reg [15:0]        p6_rms_ref;

    // Lag-1 conservation outputs
    wire               grad_valid_out;
    wire signed [15:0] omega_curr_out;
    wire signed [15:0] dsdx_curr_out;
    wire signed [15:0] dsdy_curr_out;
    wire [47:0]        acc_ke;
    wire [47:0]        acc_raw_enstr;
    wire signed [47:0] acc_lag1_enstr;
    wire [47:0]        acc_scalar_var;
    wire signed [47:0] acc_scalar_lag1;
    wire [31:0]        valid_pix_count;

    // Patch P6 outputs
    wire [47:0] sum_sq_ch0, sum_sq_ch1, sum_sq_ch2, sum_sq_ch3, sum_sq_ch4;
    wire [31:0] exceed_ch0, exceed_ch1, exceed_ch2, exceed_ch3, exceed_ch4;

    lag1_conservation_core #(
        .MAX_W  (MAX_W),
        .ADDR_W (ADDR_W)
    ) u_lag1 (
        .clk             (clk),
        .rst_n           (rst_n),
        .enable          (reg_enable),
        .frame_start     (reg_frame_start),
        .grid_w_minus1   (reg_grid_w_m1),
        .pix_valid       (fluid_pix_valid),
        .u_in            (fluid_u_in),
        .v_in            (fluid_v_in),
        .s_in            (fluid_s_in),
        .omega_prev_in   (fluid_om_prev),
        .dsdx_prev_in    (fluid_dsx_prev),
        .dsdy_prev_in    (fluid_dsy_prev),
        .grad_valid_out  (grad_valid_out),
        .omega_curr_out  (omega_curr_out),
        .dsdx_curr_out   (dsdx_curr_out),
        .dsdy_curr_out   (dsdy_curr_out),
        .acc_ke          (acc_ke),
        .acc_raw_enstr   (acc_raw_enstr),
        .acc_lag1_enstr  (acc_lag1_enstr),
        .acc_scalar_var  (acc_scalar_var),
        .acc_scalar_lag1 (acc_scalar_lag1),
        .valid_pix_count (valid_pix_count)
    );

    patch_p6_rms_core u_patch_p6 (
        .clk         (clk),
        .rst_n       (rst_n),
        .enable      (reg_enable),
        .frame_start (reg_frame_start),
        .pix_valid   (p6_pix_valid),
        .ch_idx      (p6_ch_idx),
        .pix_in      (p6_pix_in),
        .rms_ref_in  (p6_rms_ref),
        .sum_sq_ch0  (sum_sq_ch0),
        .sum_sq_ch1  (sum_sq_ch1),
        .sum_sq_ch2  (sum_sq_ch2),
        .sum_sq_ch3  (sum_sq_ch3),
        .sum_sq_ch4  (sum_sq_ch4),
        .exceed_ch0  (exceed_ch0),
        .exceed_ch1  (exceed_ch1),
        .exceed_ch2  (exceed_ch2),
        .exceed_ch3  (exceed_ch3),
        .exceed_ch4  (exceed_ch4)
    );

    // Synchronized SPI slave telemetry shifter (samples SCK in core clock domain)
    reg [2:0]  spi_sck_sync;
    reg [1:0]  spi_cs_sync;
    reg [31:0] spi_shift_tx;
    reg [7:0]  spi_rx_cmd;
    reg [5:0]  spi_bit_cnt;

    wire spi_sck_rise = (spi_sck_sync[2:1] == 2'b01);
    wire spi_cs_fall  = (spi_cs_sync == 2'b10);
    wire spi_active   = ~spi_cs_sync[1];
    assign spi_miso   = spi_shift_tx[31];

    assign irq_frame_done = (valid_pix_count != 32'd0) && grad_valid_out;
    assign led_heartbeat  = hb_counter[23];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_enable      <= 1'b1;
            reg_mode_p6     <= 1'b0;
            reg_frame_start <= 1'b0;
            reg_grid_w_m1   <= MAX_W - 1;
            reg_grid_h      <= MAX_W;
            hb_counter      <= 24'd0;
            fluid_pix_valid <= 1'b0;
            fluid_u_in      <= 16'sd0;
            fluid_v_in      <= 16'sd0;
            fluid_s_in      <= 16'sd0;
            fluid_om_prev   <= 16'sd0;
            fluid_dsx_prev  <= 16'sd0;
            fluid_dsy_prev  <= 16'sd0;
            p6_pix_valid    <= 1'b0;
            p6_ch_idx       <= 3'd0;
            p6_pix_in       <= 16'd0;
            p6_rms_ref      <= 16'd256;
            bus_rdata       <= 32'd0;
            bus_ready       <= 1'b0;
            spi_sck_sync    <= 3'b000;
            spi_cs_sync     <= 2'b11;
            spi_shift_tx    <= {SILICON_ID, 24'h000000};
            spi_rx_cmd      <= 8'd0;
            spi_bit_cnt     <= 6'd0;
        end else begin
            hb_counter      <= hb_counter + 24'd1;
            reg_frame_start <= 1'b0;
            fluid_pix_valid <= 1'b0;
            p6_pix_valid    <= 1'b0;
            bus_ready       <= bus_valid;

            // MMIO Write & Read decoding
            if (bus_valid && bus_we) begin
                case (bus_addr[7:2])
                    6'h00: begin // 0x00 CTRL_STATUS
                        reg_enable      <= bus_wdata[0];
                        reg_frame_start <= bus_wdata[2];
                        reg_mode_p6     <= bus_wdata[3];
                    end
                    6'h01: begin // 0x04 GRID_CFG
                        reg_grid_w_m1 <= bus_wdata[ADDR_W-1:0];
                        reg_grid_h    <= bus_wdata[31:16];
                    end
                    6'h02: begin // 0x08 STREAM_UV (triggers fluid pipeline step)
                        fluid_u_in      <= bus_wdata[15:0];
                        fluid_v_in      <= bus_wdata[31:16];
                        fluid_pix_valid <= 1'b1;
                    end
                    6'h03: begin // 0x0C STREAM_S_PREV (pre-load before STREAM_UV)
                        fluid_s_in    <= bus_wdata[15:0];
                        fluid_om_prev <= bus_wdata[31:16];
                    end
                    6'h0A: begin // 0x28 STREAM_DS_PREV (pre-load scalar Lag-1 grads)
                        fluid_dsx_prev <= bus_wdata[15:0];
                        fluid_dsy_prev <= bus_wdata[31:16];
                    end
                    6'h0B: begin // 0x2C P6_CH_STREAM (triggers Patch P6 step)
                        p6_pix_in    <= bus_wdata[15:0];
                        p6_ch_idx    <= bus_wdata[18:16];
                        p6_rms_ref   <= {bus_wdata[31:20], 4'b0000};
                        p6_pix_valid <= 1'b1;
                    end
                    default: begin end
                endcase
            end else if (bus_valid && !bus_we) begin
                case (bus_addr[7:2])
                    6'h00: bus_rdata <= {SILICON_ID, 7'd0, irq_frame_done, 12'd0, reg_mode_p6, 2'b00, reg_enable};
                    6'h01: bus_rdata <= {reg_grid_h, {(16-ADDR_W){1'b0}}, reg_grid_w_m1};
                    6'h04: bus_rdata <= acc_ke[31:0];
                    6'h05: bus_rdata <= {16'd0, acc_ke[47:32]};
                    6'h06: bus_rdata <= acc_lag1_enstr[31:0];
                    6'h07: bus_rdata <= {{16{acc_lag1_enstr[47]}}, acc_lag1_enstr[47:32]};
                    6'h08: bus_rdata <= acc_raw_enstr[31:0];
                    6'h09: bus_rdata <= acc_scalar_lag1[31:0];
                    6'h0A: bus_rdata <= acc_scalar_var[31:0];
                    6'h0C: bus_rdata <= sum_sq_ch0[47:16];
                    6'h0D: bus_rdata <= sum_sq_ch1[47:16];
                    6'h0E: bus_rdata <= sum_sq_ch2[47:16];
                    6'h0F: bus_rdata <= sum_sq_ch3[47:16];
                    6'h10: bus_rdata <= sum_sq_ch4[47:16];
                    6'h11: bus_rdata <= exceed_ch0;
                    6'h12: bus_rdata <= exceed_ch1;
                    6'h13: bus_rdata <= exceed_ch2;
                    6'h14: bus_rdata <= exceed_ch3;
                    6'h15: bus_rdata <= exceed_ch4;
                    6'h16: bus_rdata <= valid_pix_count;
                    6'h17: bus_rdata <= {dsdx_curr_out, omega_curr_out};
                    default: bus_rdata <= 32'h0000_0000;
                endcase
            end

            // SPI telemetry slave synchronization
            spi_sck_sync <= {spi_sck_sync[1:0], spi_sck};
            spi_cs_sync  <= {spi_cs_sync[0], spi_cs_n};

            if (spi_cs_fall) begin
                spi_bit_cnt  <= 6'd0;
                spi_shift_tx <= {SILICON_ID, acc_lag1_enstr[39:16]};
            end else if (spi_active && spi_sck_rise) begin
                spi_rx_cmd   <= {spi_rx_cmd[6:0], spi_mosi};
                spi_shift_tx <= {spi_shift_tx[30:0], 1'b0};
                spi_bit_cnt  <= spi_bit_cnt + 6'd1;
                if (spi_bit_cnt == 6'd7) begin
                    case ({spi_rx_cmd[6:0], spi_mosi})
                        8'h01: spi_shift_tx <= acc_ke[47:16];
                        8'h02: spi_shift_tx <= acc_lag1_enstr[47:16];
                        8'h03: spi_shift_tx <= acc_raw_enstr[47:16];
                        8'h04: spi_shift_tx <= acc_scalar_lag1[47:16];
                        8'h05: spi_shift_tx <= exceed_ch0;
                        default: spi_shift_tx <= {SILICON_ID, valid_pix_count[23:0]};
                    endcase
                end
            end
        end
    end

endmodule

`default_nettype wire
