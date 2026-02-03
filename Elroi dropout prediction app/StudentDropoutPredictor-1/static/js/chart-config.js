/**
 * Chart.js matrix controller plugin for correlation heatmap
 * Based on the Chart.js matrix controller
 */
Chart.register({
    id: 'matrix',
    defaults: {
        borderWidth: 1,
        borderColor: 'rgba(0, 0, 0, 0.1)',
        backgroundColor: 'rgba(0, 0, 0, 0.5)',
        width: 20,
        height: 20
    },
    controller: {
        // This extends the Chart.js DatasetController
        initialize() {
            this.enableOptionSharing = true;
        },
        
        // Update the controller with new data
        update(mode) {
            // Call parent method to handle standard rendering logic
            const meta = this._cachedMeta;
            const elements = meta.data || [];
            
            this.updateElements(elements, 0, elements.length, mode);
        },
        
        // Update individual elements
        updateElements(elements, start, count, mode) {
            const reset = mode === 'reset';
            const dataset = this.getDataset();
            const data = dataset.data || [];
            const me = this;
            const meta = me._cachedMeta;
            const xScale = meta.xScale;
            const yScale = meta.yScale;
            
            for (let i = start; i < start + count; i++) {
                const parsed = data[i];
                const x = xScale.getPixelForValue(parsed.x, i);
                const y = yScale.getPixelForValue(parsed.y, i);
                
                const properties = {
                    x,
                    y,
                    width: me.resolveDataElementOption(i, 'width'),
                    height: me.resolveDataElementOption(i, 'height')
                };
                
                me.updateElement(elements[i], i, properties, mode);
            }
        },
        
        // Draw method
        draw() {
            const meta = this._cachedMeta;
            const elements = meta.data || [];
            
            for (let i = 0; i < elements.length; i++) {
                const element = elements[i];
                const ctx = this.chart.ctx;
                
                // Draw the element (rectangle)
                ctx.fillStyle = this.resolveDataElementOption(i, 'backgroundColor');
                ctx.strokeStyle = this.resolveDataElementOption(i, 'borderColor');
                ctx.lineWidth = this.resolveDataElementOption(i, 'borderWidth');
                
                ctx.beginPath();
                ctx.rect(
                    element.x - element.width / 2,
                    element.y - element.height / 2,
                    element.width,
                    element.height
                );
                ctx.fill();
                
                if (ctx.lineWidth > 0) {
                    ctx.stroke();
                }
                
                // Add value text if needed
                const data = this.getDataset().data[i];
                if (data && data.v !== undefined) {
                    ctx.fillStyle = Math.abs(data.v) > 0.5 ? 'white' : 'black';
                    ctx.font = '10px Arial';
                    ctx.textAlign = 'center';
                    ctx.textBaseline = 'middle';
                    ctx.fillText(data.v.toFixed(2), element.x, element.y);
                }
            }
        }
    },
    element: {
        properties: {
            x: 'number',
            y: 'number',
            width: 'number',
            height: 'number'
        },
        
        // Use basic rectangle drawing
        draw(ctx) {
            const { x, y, width, height } = this;
            
            ctx.fillRect(x - width / 2, y - height / 2, width, height);
            
            if (ctx.lineWidth > 0) {
                ctx.strokeRect(x - width / 2, y - height / 2, width, height);
            }
        }
    }
});
