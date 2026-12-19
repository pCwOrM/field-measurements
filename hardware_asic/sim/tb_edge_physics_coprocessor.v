// SPDX-License-Identifier: Apache-2.0
// Testbench: tb_edge_physics_coprocessor.v
// Standard IEEE-1364 testbench compatible with Icarus Verilog, Verilator & cocotb.

`timescale 1ns/1ps

module tb_edge_physics_coprocessor;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         bus_valid = 1'b0;
    reg         bus_we = 1'b0;
    reg  [7:0]  bus_addr = 8'd0;
    reg  [31:0] bus_wdata = 32'd0;
    wire [31:0] bus_rdata;
    wire        bus_ready;
    reg         spi_sck = 1'b0;
    reg         spi_cs_n = 1'b1;
    reg         spi_mosi = 1'b0;
    wire        spi_miso;
    wire        irq_frame_done;
    wire        led_heartbeat;

    always #20 clk = ~clk; // 25 MHz GF180MCU nominal clock

    edge_physics_coprocessor #(
        .MAX_W  (8),
        .ADDR_W (3)
    ) dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .bus_valid      (bus_valid),
        .bus_we         (bus_we),
        .bus_addr       (bus_addr),
        .bus_wdata      (bus_wdata),
        .bus_rdata      (bus_rdata),
        .bus_ready      (bus_ready),
        .spi_sck        (spi_sck),
        .spi_cs_n       (spi_cs_n),
        .spi_mosi       (spi_mosi),
        .spi_miso       (spi_miso),
        .irq_frame_done (irq_frame_done),
        .led_heartbeat  (led_heartbeat)
    );

    task mmio_write(input [7:0] addr, input [31:0] data);
        begin
            @(posedge clk);
            bus_valid <= 1'b1;
            bus_we    <= 1'b1;
            bus_addr  <= addr;
            bus_wdata <= data;
            @(posedge clk);
            bus_valid <= 1'b0;
            bus_we    <= 1'b0;
        end
    endtask

    task mmio_read(input [7:0] addr, output [31:0] data);
        begin
            @(posedge clk);
            bus_valid <= 1'b1;
            bus_we    <= 1'b0;
            bus_addr  <= addr;
            @(posedge clk);
            bus_valid <= 1'b0;
            #1;
            data = bus_rdata;
        end
    endtask

    integer r, c;
    reg [31:0] id_reg, ke_lo, lag1_lo, pcount;

    initial begin
        rst_n = 1'b0;
        #100;
        rst_n = 1'b1;

        // 1. Check Silicon ID = 0xE7
        mmio_read(8'h00, id_reg);
        if (id_reg[31:24] !== 8'hE7) begin
            $display("[FAIL] Unexpected Silicon ID: %h", id_reg[31:24]);
            $finish;
        end
        $display("[PASS] Silicon ID verified: 0x%h", id_reg[31:24]);

        // 2. Configure 8x8 frame and trigger frame_start
        mmio_write(8'h04, 32'h0008_0007);
        mmio_write(8'h00, 32'h0000_0005);

        // 3. Stream synthetic shear vortex field (8x8 = 64 pixels; 4-cycle Dual-MAC pace)
        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                mmio_write(8'h0C, {16'sd120, 16'sd64}); // omega_prev=120, s=64
                mmio_write(8'h08, {(c * 16'sd80), (r * 16'sd60)}); // v, u
                repeat (4) @(posedge clk);
            end
        end
        #120;

        mmio_read(8'h10, ke_lo);
        mmio_read(8'h18, lag1_lo);
        mmio_read(8'h58, pcount);
        $display("[PASS] KE_LO=%0d LAG1_ENSTR_LO=%0d VALID_PIX=%0d", ke_lo, $signed(lag1_lo), pcount);
        if (pcount !== 32'd49) begin
            $display("[FAIL] Expected 49 interior pixels on 8x8 grid, got %0d", pcount);
            $finish;
        end
        $display("ALL RTL TESTBENCH CHECKS PASSED!");
        $finish;
    end
endmodule
